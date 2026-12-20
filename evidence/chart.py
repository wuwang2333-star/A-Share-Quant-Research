"""Render a standalone comparison from the rounded annual table, with no market data."""
import csv
from math import ceil, floor
from pathlib import Path
from xml.sax.saxutils import escape

DATA = Path(__file__).resolve().parent


def render(rows):
    """Grouped returns share a zero line. Keep the partial final year distinct."""
    series = (("return_pct", "阶段十二", "#08776c"), ("benchmark_pct", "沪深 300 全收益", "#8298b4"))
    values = [float(row[key]) for row in rows for key, _, _ in series]
    high = max(25, ceil(max(values) / 25) * 25)
    low = min(-25, floor(min(values) / 25) * 25)
    width = 84 + 92 * len(rows) + 28
    top, bottom = 98, 414
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 484" width="{width}" height="484" role="img" aria-labelledby="title desc">',
        '<title id="title">年度回报对比</title>',
        '<desc id="desc">同一坐标轴比较阶段十二模拟净收益与沪深 300 全收益。最后一年为截至标注日期的区间收益。</desc>',
        f'<rect width="{width}" height="484" fill="#f7f9fc" rx="14"/>',
        '<g font-family="Arial, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">',
    ]

    def label(x, y, value, color="#41536b", anchor="middle", size=16, weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def height(value):
        return round(top + (high - value) / (high - low) * (bottom - top), 2)

    label(32, 48, "年度回报", "#112e49", "start", 26, 700)
    for x, (_, name, color) in zip((200, 344), series):
        out.append(f'<rect x="{x}" y="32" width="16" height="16" fill="{color}" rx="3"/>')
        label(x + 25, 46, name, anchor="start", size=18)
    label(width - 32, 46, f"* 截至 {rows[-1]['end_date']}", anchor="end", size=17)
    out.append(f'<rect x="{width-118}" y="76" width="88" height="390" fill="#e8eef6" rx="7"/>')
    for tick in range(low, high + 1, 25):
        y = height(tick)
        stroke = "#6b7e94" if tick == 0 else "#dbe3ec"
        out.append(f'<path d="M84 {y} H{width-28}" stroke="{stroke}" stroke-width="{1.5 if tick == 0 else 1}"/>')
        label(71, y + 5, f"{tick}%", anchor="end")

    zero = height(0)
    for i, row in enumerate(rows):
        centre = 130 + i * 92
        label(centre, 450, row["year"] + ("*" if i == len(rows)-1 else ""), size=17, weight=600)
        for offset, (key, name, fill) in zip((-25, 3), series):
            value = float(row[key])
            y = height(value)
            out.append(f'<rect x="{centre + offset}" y="{min(zero, y)}" width="22" '
                       f'height="{abs(y-zero):.2f}" fill="{fill}">'
                       f'<title>{row["year"]} · {name} {value:.2f}%</title></rect>')
        # Use the higher of the two bars to keep the strategy label clear of the benchmark.
        roof = height(max(0, float(row["return_pct"]), float(row["benchmark_pct"])))
        label(centre - 8, round(roof-10, 2), f"{float(row['return_pct']):.2f}%", "#065f57", size=16, weight=700)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    with (DATA / "annual.csv").open(encoding="utf-8", newline="") as stream:
        result = render(list(csv.DictReader(stream)))
    (DATA / "annual.svg").write_bytes(result.encode("utf-8"))
