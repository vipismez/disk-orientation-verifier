from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import statistics
import time

ModelName = str
ReferenceName = str
MODELS: tuple[ModelName, ModelName] = ("disk", "rod")
REFERENCES: tuple[ReferenceName, ReferenceName] = ("horizontal", "vertical")


def model_chinese_name(model: ModelName) -> str:
    if model == "disk":
        return "圆盘"
    if model == "rod":
        return "杆子"
    raise ValueError(f"unsupported model: {model}")


def reference_chinese_name(reference: ReferenceName) -> str:
    if reference == "horizontal":
        return "水平面"
    if reference == "vertical":
        return "垂直方向"
    raise ValueError(f"unsupported reference: {reference}")


def formula_text(model: ModelName, reference: ReferenceName) -> str:
    if reference == "horizontal":
        if model == "disk":
            return "P(α < β) = 1 - cos β"
        if model == "rod":
            return "P(α < β) = sin β"
    if reference == "vertical":
        if model == "disk":
            return "P(α < β) = sin β"
        if model == "rod":
            return "P(α < β) = 1 - cos β"
    raise ValueError(f"unsupported model/reference: {model}/{reference}")


def analytical_probability(angle_deg: float, model: ModelName, reference: ReferenceName) -> float:
    angle_rad = math.radians(angle_deg)
    if reference == "horizontal":
        if model == "disk":
            return 1.0 - math.cos(angle_rad)
        if model == "rod":
            return math.sin(angle_rad)
    if reference == "vertical":
        if model == "disk":
            return math.sin(angle_rad)
        if model == "rod":
            return 1.0 - math.cos(angle_rad)
    raise ValueError(f"unsupported model/reference: {model}/{reference}")


def sample_random_tilt_deg(rng: random.Random, model: ModelName, reference: ReferenceName) -> float:
    z_abs = abs(rng.uniform(-1.0, 1.0))
    if reference == "horizontal":
        if model == "disk":
            return math.degrees(math.acos(z_abs))
        if model == "rod":
            return math.degrees(math.asin(z_abs))
    if reference == "vertical":
        if model == "disk":
            return math.degrees(math.asin(z_abs))
        if model == "rod":
            return math.degrees(math.acos(z_abs))
    raise ValueError(f"unsupported model/reference: {model}/{reference}")


def monte_carlo_probability(
    angle_deg: float,
    samples: int,
    seed: int | None,
    model: ModelName,
    reference: ReferenceName,
) -> tuple[float, float]:
    rng = random.Random(seed)
    hits = 0

    for _ in range(samples):
        if sample_random_tilt_deg(rng, model, reference) < angle_deg:
            hits += 1

    probability = hits / samples
    standard_error = math.sqrt(probability * (1.0 - probability) / samples)
    return probability, standard_error


def repeated_trials(
    angle_deg: float,
    samples: int,
    trials: int,
    seed: int | None,
    model: ModelName,
    reference: ReferenceName,
) -> dict[str, float]:
    base_rng = random.Random(seed)
    estimates: list[float] = []

    for _ in range(trials):
        trial_seed = base_rng.randrange(0, 2**63)
        estimate, _ = monte_carlo_probability(angle_deg, samples, trial_seed, model, reference)
        estimates.append(estimate)

    return {
        "mean": statistics.fmean(estimates),
        "min": min(estimates),
        "max": max(estimates),
        "stdev": statistics.pstdev(estimates),
    }


def _format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _polyline_points(
    model: ModelName,
    reference: ReferenceName,
    x_max: float,
    y_max: float,
    x0: float,
    y0: float,
    width: float,
    height: float,
) -> str:
    points: list[str] = []
    step_count = max(200, int(x_max * 6))
    for index in range(step_count + 1):
        angle = x_max * index / step_count
        probability = analytical_probability(angle, model, reference)
        px = x0 + (angle / x_max) * width
        py = y0 + (1.0 - probability / y_max) * height
        points.append(f"{px:.2f},{py:.2f}")
    return " ".join(points)


def _comparison_chart(
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    reference: ReferenceName,
    x_max: float,
    y_max: float,
    highlight_angle_deg: float,
) -> str:
    chart_left = x + 80
    chart_top = y + 45
    chart_width = width - 110
    chart_height = height - 110

    def map_x(angle_deg: float) -> float:
        return chart_left + (angle_deg / x_max) * chart_width

    def map_y(probability: float) -> float:
        return chart_top + (1.0 - probability / y_max) * chart_height

    grid_lines: list[str] = []
    for y_tick in range(6):
        probability = y_max * y_tick / 5
        y_pos = map_y(probability)
        grid_lines.append(
            f'<line x1="{chart_left:.2f}" y1="{y_pos:.2f}" x2="{chart_left + chart_width:.2f}" y2="{y_pos:.2f}" stroke="#d6d9df" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{chart_left - 12:.2f}" y="{y_pos + 4:.2f}" text-anchor="end" font-size="12" fill="#334155">{_format_percent(probability)}</text>'
        )

    for index in range(7):
        angle = x_max * index / 6
        x_pos = map_x(angle)
        grid_lines.append(
            f'<line x1="{x_pos:.2f}" y1="{chart_top:.2f}" x2="{x_pos:.2f}" y2="{chart_top + chart_height:.2f}" stroke="#eef1f5" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{x_pos:.2f}" y="{chart_top + chart_height + 22:.2f}" text-anchor="middle" font-size="12" fill="#334155">{angle:.0f}°</text>'
        )

    disk_points = _polyline_points("disk", reference, x_max, y_max, chart_left, chart_top, chart_width, chart_height)
    rod_points = _polyline_points("rod", reference, x_max, y_max, chart_left, chart_top, chart_width, chart_height)

    disk_p = analytical_probability(highlight_angle_deg, "disk", reference)
    rod_p = analytical_probability(highlight_angle_deg, "rod", reference)
    hx = map_x(min(highlight_angle_deg, x_max))

    mark_elements = ""
    if highlight_angle_deg <= x_max:
        mark_elements = (
            f'<line x1="{hx:.2f}" y1="{chart_top:.2f}" x2="{hx:.2f}" y2="{chart_top + chart_height:.2f}" stroke="#1f2937" stroke-width="1.5" stroke-dasharray="6 4" />'
            f'<circle cx="{hx:.2f}" cy="{map_y(disk_p):.2f}" r="5" fill="#0f766e" />'
            f'<circle cx="{hx:.2f}" cy="{map_y(rod_p):.2f}" r="5" fill="#b45309" />'
            f'<text x="{hx + 10:.2f}" y="{map_y(disk_p) - 8:.2f}" font-size="12" fill="#115e59">圆盘: {_format_percent(disk_p)}</text>'
            f'<text x="{hx + 10:.2f}" y="{map_y(rod_p) - 8:.2f}" font-size="12" fill="#92400e">杆子: {_format_percent(rod_p)}</text>'
        )

    return f'''
    <g>
      <rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="18" fill="#ffffff" stroke="#d6d9df" stroke-width="1.2" />
      <text x="{x + 24:.2f}" y="{y + 28:.2f}" font-size="18" font-weight="700" fill="#0f172a">{title}</text>
      {''.join(grid_lines)}
      <rect x="{chart_left:.2f}" y="{chart_top:.2f}" width="{chart_width:.2f}" height="{chart_height:.2f}" fill="none" stroke="#94a3b8" stroke-width="1.2" />
      <polyline fill="none" stroke="#0f766e" stroke-width="3" points="{disk_points}" />
      <polyline fill="none" stroke="#b45309" stroke-width="3" points="{rod_points}" />
      {mark_elements}
      <text x="{chart_left + chart_width / 2:.2f}" y="{y + height - 18:.2f}" text-anchor="middle" font-size="12" fill="#334155">夹角阈值 β（度）</text>
      <text x="{x + 18:.2f}" y="{chart_top + chart_height / 2:.2f}" transform="rotate(-90 {x + 18:.2f} {chart_top + chart_height / 2:.2f})" text-anchor="middle" font-size="12" fill="#334155">概率</text>
    </g>
    '''


def write_probability_comparison_svg(output_path: str | Path, highlight_angle_deg: float) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    disk_horizontal = analytical_probability(highlight_angle_deg, "disk", "horizontal")
    rod_horizontal = analytical_probability(highlight_angle_deg, "rod", "horizontal")
    disk_vertical = analytical_probability(highlight_angle_deg, "disk", "vertical")
    rod_vertical = analytical_probability(highlight_angle_deg, "rod", "vertical")

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="820" viewBox="0 0 1280 820" role="img" aria-labelledby="title desc">
  <title id="title">Disk and Rod Probability Comparison</title>
  <desc id="desc">圆盘与杆子在各向同性随机朝向下，与水平面和垂直方向夹角阈值概率的对比图。</desc>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f8fafc" />
      <stop offset="100%" stop-color="#e2e8f0" />
    </linearGradient>
  </defs>
  <rect width="1280" height="820" fill="url(#bg)" />
  <text x="60" y="70" font-size="34" font-weight="700" fill="#0f172a">圆盘 vs 杆子：夹角概率对比</text>
  <text x="60" y="108" font-size="18" fill="#334155">β = {highlight_angle_deg:.2f}°；水平面: 圆盘 {_format_percent(disk_horizontal)} / 杆子 {_format_percent(rod_horizontal)}</text>
  <text x="60" y="133" font-size="18" fill="#334155">β = {highlight_angle_deg:.2f}°；垂直方向: 圆盘 {_format_percent(disk_vertical)} / 杆子 {_format_percent(rod_vertical)}</text>
  <rect x="60" y="124" width="14" height="14" fill="#0f766e" /><text x="82" y="136" font-size="13" fill="#115e59">圆盘曲线</text>
  <rect x="210" y="124" width="14" height="14" fill="#b45309" /><text x="232" y="136" font-size="13" fill="#92400e">杆子曲线</text>
  {_comparison_chart(60, 170, 560, 580, '与水平面夹角（0° 到 90°）', 'horizontal', 90.0, 1.0, highlight_angle_deg)}
  {_comparison_chart(660, 170, 560, 580, '与垂直方向夹角（0° 到 90°）', 'vertical', 90.0, 1.0, highlight_angle_deg)}
  <text x="60" y="790" font-size="14" fill="#475569">与垂直方向场景下，圆盘和杆子的概率关系与水平面场景互换。</text>
</svg>
'''
    output.write_text(svg, encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="同时验证圆盘和杆子在随机朝向下，与水平面和垂直方向夹角小于阈值的概率。",
    )
    parser.add_argument("--angle", type=float, default=10.0, help="角度阈值（度）。")
    parser.add_argument("--samples", type=int, default=1_000_000, help="每次 Monte Carlo 的采样数。")
    parser.add_argument("--trials", type=int, default=5, help="重复 Monte Carlo 次数。")
    parser.add_argument("--seed", type=int, default=20260409, help="随机种子基值。")
    parser.add_argument("--plot", type=Path, default=Path("orientation-comparison.svg"), help="SVG 对比图输出路径。")
    return parser


def run_model_experiment(
    angle_deg: float,
    samples: int,
    trials: int,
    seed: int | None,
    model: ModelName,
    reference: ReferenceName,
) -> dict[str, float]:
    exact_probability = analytical_probability(angle_deg, model, reference)
    estimate, standard_error = monte_carlo_probability(angle_deg, samples, seed, model, reference)
    trials_summary = repeated_trials(angle_deg, samples, trials, seed, model, reference)
    return {
        "exact": exact_probability,
        "estimate": estimate,
        "standard_error": standard_error,
        "mean": trials_summary["mean"],
        "min": trials_summary["min"],
        "max": trials_summary["max"],
        "stdev": trials_summary["stdev"],
    }


def main() -> None:
    args = build_parser().parse_args()

    if not 0.0 <= args.angle <= 90.0:
        raise ValueError("angle 必须在 0 到 90 度之间")
    if args.samples <= 0:
        raise ValueError("samples 必须为正整数")
    if args.trials <= 0:
        raise ValueError("trials 必须为正整数")

    start = time.perf_counter()
    results: dict[ReferenceName, dict[ModelName, dict[str, float]]] = {}

    for reference in REFERENCES:
        results[reference] = {}
        for model in MODELS:
            model_offset = 0 if model == "disk" else 1_000_000_007
            reference_offset = 0 if reference == "horizontal" else 2_000_000_014
            seed = None if args.seed is None else args.seed + model_offset + reference_offset
            results[reference][model] = run_model_experiment(args.angle, args.samples, args.trials, seed, model, reference)

    plot_path = write_probability_comparison_svg(args.plot, args.angle)
    elapsed = time.perf_counter() - start

    print(f"角度阈值: {args.angle:.4f} 度")
    print("模型: 圆盘平面 / 杆子方向；参考: 水平面 / 垂直方向")
    print()

    for reference in REFERENCES:
        print(f"== 与{reference_chinese_name(reference)}夹角 < {args.angle:.2f}° ==")
        for model in MODELS:
            info = results[reference][model]
            print(f"[{model_chinese_name(model)}]")
            print(f"解析公式:            {formula_text(model, reference)}")
            print(f"解析概率:            {info['exact']:.8%}")
            print(f"Monte Carlo 估计:    {info['estimate']:.8%}")
            print(f"绝对误差:            {abs(info['estimate'] - info['exact']):.8%}")
            print(f"标准误差:            {info['standard_error']:.8%}")
            print(f"重复试验次数:        {args.trials}")
            print(f"重复试验均值:        {info['mean']:.8%}")
            print(f"重复试验最小值:      {info['min']:.8%}")
            print(f"重复试验最大值:      {info['max']:.8%}")
            print(f"重复试验总体标准差:  {info['stdev']:.8%}")
            print()
        print()

    print(f"总耗时:              {elapsed:.3f} 秒")
    print(f"对比图输出:          {plot_path}")


if __name__ == "__main__":
    main()
