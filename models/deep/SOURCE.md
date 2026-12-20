# 训练实现摘录

以下代码来自上游模型实现。各片段只删除公共缩进，相邻块之间可能省略配置、系数或其他实现。原片段依赖完整的训练环境。仓库另提供[合成训练程序](loop.py)与[架构和测试说明](README.md)。

## 1　按证券标识提取历史序列

上游按全局证券标识取出历史序列，当日槽位顺序决定本批次的布局。时间轴还包含信号日前的预热行。负标识表示无效槽位，取数时临时指向第零列。后续截面运算需要使用 `valid` 掩码排除这些占位值。

**stage06_capacity_train.py · L177–188**

```python
def scores(net, m, ids):
    stock = m["ids"][ids]
    valid = stock >= 0
    sequence=None
    if net.family in ("gru","tcn"):
        timeline = ids[:, None] + torch.arange(20,device=ids.device)[None,:]
        sequence = history(m["device"])[timeline[:,None,:],stock.clamp_min(0)[:,:,None].long()]
    use_cuda = m["device"]=="cuda"
    autocast = torch.autocast("cuda",dtype=torch.float16) if use_cuda else nullcontext()
    with autocast:
        z = net(m["x"][ids].float(), m["c"][ids], valid, sequence if use_cuda or sequence is None else sequence.float())
    return z
```

## 2　梯度、掩码和日期权重

同一天的损失先按有效行数取均值，再跨日等权平均。缺失标签需事先填入有限占位值，因为 NaN 乘以零仍会得到 NaN。此时空掩码日的损失为零，仍参与跨日平均。配对抽样要求两侧标签均有效且取值不同。

**stage06_fullpool_train.py · L66–67**

```python
def daily_loss(value,mask):
    return ((value*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
```


**stage06_fullpool_train.py · L79–81**

```python
diff=y[...,3].gather(1,a)-y[...,3].gather(1,c)
choose=v.gather(1,a)&v.gather(1,c)&diff.ne(0.)
margin=z[...,3].gather(1,a)-z[...,3].gather(1,c)
```

[GRU 训练循环](../README.md)按固定轮数执行，反向传播后先取消梯度缩放，再裁剪梯度。市场背景树的早停样本有单独的[时间安排](../../data_pipeline/deep/README.md)。

**stage06_capacity_train.py · L219–221**

```python
optimizer.zero_grad(set_to_none=True)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
```


**stage06_capacity_train.py · L223–226**

```python
    scaler.step(optimizer)
    scaler.update()
    total+=loss.detach()*len(ids)
losses.append(float(total.cpu())/len(train))
```

## 3　同日相关度标签

排序树只在同一日期内部打乱证券顺序。标签和特征矩阵使用同一对索引 `di`、`si`。两个二值标签互斥，依次映射为上尾、普通、下尾三个等级，对应 2、1、0。合成训练不覆盖模型保存与重新加载后的排名一致性。

**stage06_direction_trees.py · L115–124**

```python
di = np.repeat(train, group)
si = np.concatenate([rng.permutation(np.flatnonzero(row)) for row in valid])
y = meta["labels"][di, si, 4:6]
if not (np.isin(y, [0, 1]).all() and (y.sum(axis=1) <= 1).all()):
    raise ValueError("Winner/ordinary/loser labels are not mutually exclusive")
relevance = (1 + y[:, 0]-y[:, 1]).astype("int32")
dset = lib.Dataset(matrix(panel, meta, di, si), label=relevance, group=group)
seed_opts = {"seed":seed, "data_random_seed":seed, "bagging_seed":seed, "feature_fraction_seed":seed}
t0 = time.monotonic()
model = lib.train(dict(PARAMS, **seed_opts), dset, num_boost_round=ROUNDS)
```

## 4　日级路由的拟合样本

混合预测和各专家输出共同参与监督。日状态的均值和标准差使用拟合区间估计，梯度按日期批次更新。专家输入子集、实际路由映射、损失权重、投票和组合规则已省略。

**experts9.py · L96–102**

```python
def loss(model,inputs,elig,y):
    pred,heads,route,shift=model(*inputs)
    scores=torch.cat([pred.unsqueeze(1),heads],dim=1)
    util=y[:,None,:]
    valid=elig[:,None,:]
    n=valid.sum(-1).clip(min=1)
    covariance=(scores*util*valid).sum(-1)/n
```


**experts9.py · L110–118**

```python
def normalize_state(states,hi):
    mean=states[:hi].mean(axis=0,dtype=np.float64).astype(np.float32)
    sd=states[:hi].std(axis=0,dtype=np.float64).clip(min=1.e-5).astype(np.float32)
    return mean,sd

def to_inputs(data,device,mean,sd):
    x,state,prior,live=data
    state=((state-mean)/sd).clip(-3.,3.)
    return [torch.as_tensor(v,device=device) for v in (x,state,prior,live)]
```


**experts9.py · L128–135**

```python
def fit(data,ok,target,device,seed):
    initialise(seed)
    hi=len(target)
    mean,sd=normalize_state(data[1],hi)
    v=to_inputs(data,device,mean,sd)
    target,ok=[torch.as_tensor(a,device=device) for a in (target,ok)]
    assert all(len(a)==hi for a in v)
    model=Routed(v[1].shape[-1]).to(device)
```


**experts9.py · L140–148**

```python
for i in range(STEPS):
    model.train()
    losses=[]
    for ix in torch.randperm(hi,generator=gen).split(BATCH):
        ix=ix.to(device)
        batch=[torch.index_select(t,0,ix) for t in v]
        opt.zero_grad(set_to_none=True)
        f=loss(model,batch,ok[ix],target[ix])
        f.backward()
```

`hi` 取决于传入目标的长度，标签成熟日和状态截断日由上游切分确定。批次内的均衡约束可能掩盖单日权重集中。[匿名路由分布](../../evidence/deep/routing.csv)给出了聚合路由的有效专家数和最高权重分位数。
