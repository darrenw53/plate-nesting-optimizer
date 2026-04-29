import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Part:
    part_id: str
    width: float
    length: float
    quantity: int
    grain_dimension: str
    allow_rotation: bool


@dataclass
class PlacedPart:
    part_id: str
    x: float
    y: float
    width: float
    length: float
    rotated: bool


@dataclass
class FreeRect:
    x: float
    y: float
    width: float
    length: float


def expand_parts(parts: List[Part]) -> List[Part]:
    expanded = []
    for part in parts:
        for i in range(part.quantity):
            expanded.append(
                Part(
                    part_id=f"{part.part_id}-{i + 1}",
                    width=part.width,
                    length=part.length,
                    quantity=1,
                    grain_dimension=part.grain_dimension,
                    allow_rotation=part.allow_rotation,
                )
            )
    return expanded


def orientation_options(part: Part, global_grain: str) -> List[Tuple[float, float, bool]]:
    """
    Returns allowable orientations as (width, length, rotated).

    Plate coordinate convention:
    - Width runs horizontally / X direction.
    - Length runs vertically / Y direction.

    Grain rules:
    - If grain is locked horizontal and the part's grain dimension is width,
      width must remain horizontal.
    - If grain is locked vertical and the part's grain dimension is length,
      length must remain vertical.
    - If rotation is disabled, only the original orientation is allowed.
    """
    base = [(part.width, part.length, False)]

    if not part.allow_rotation:
        return base

    rotated = (part.length, part.width, True)

    if global_grain == "No grain restriction":
        return base + [rotated]

    if global_grain == "Horizontal":
        if part.grain_dimension == "Width dimension follows grain":
            return base
        if part.grain_dimension == "Length dimension follows grain":
            return [rotated]

    if global_grain == "Vertical":
        if part.grain_dimension == "Length dimension follows grain":
            return base
        if part.grain_dimension == "Width dimension follows grain":
            return [rotated]

    return base


def can_fit(rect: FreeRect, width: float, length: float) -> bool:
    return width <= rect.width and length <= rect.length


def split_free_rect(rect: FreeRect, used_width: float, used_length: float, spacing: float) -> List[FreeRect]:
    """
    Guillotine split after placing a part in the lower-left corner of the free rectangle.
    Creates right and top free rectangles.
    """
    new_rects = []

    remaining_right_width = rect.width - used_width - spacing
    if remaining_right_width > 0:
        new_rects.append(
            FreeRect(
                x=rect.x + used_width + spacing,
                y=rect.y,
                width=remaining_right_width,
                length=used_length,
            )
        )

    remaining_top_length = rect.length - used_length - spacing
    if remaining_top_length > 0:
        new_rects.append(
            FreeRect(
                x=rect.x,
                y=rect.y + used_length + spacing,
                width=rect.width,
                length=remaining_top_length,
            )
        )

    return new_rects


def prune_free_rects(free_rects: List[FreeRect]) -> List[FreeRect]:
    """Remove rectangles fully contained inside another rectangle."""
    pruned = []
    for i, rect in enumerate(free_rects):
        contained = False
        for j, other in enumerate(free_rects):
            if i == j:
                continue
            if (
                rect.x >= other.x
                and rect.y >= other.y
                and rect.x + rect.width <= other.x + other.width
                and rect.y + rect.length <= other.y + other.length
            ):
                contained = True
                break
        if not contained:
            pruned.append(rect)
    return pruned


def nest_parts(
    parts: List[Part],
    plate_width: float,
    plate_length: float,
    edge_clearance: float,
    spacing: float,
    global_grain: str,
) -> Tuple[List[PlacedPart], List[Part], float, float]:
    usable_width = plate_width - 2 * edge_clearance
    usable_length = plate_length - 2 * edge_clearance

    free_rects = [FreeRect(edge_clearance, edge_clearance, usable_width, usable_length)]
    placed: List[PlacedPart] = []
    failed: List[Part] = []

    expanded = expand_parts(parts)
    expanded.sort(key=lambda p: p.width * p.length, reverse=True)

    for part in expanded:
        best_choice = None
        best_score = None

        for rect_index, rect in enumerate(free_rects):
            for width, length, rotated in orientation_options(part, global_grain):
                if can_fit(rect, width, length):
                    waste_score = (rect.width * rect.length) - (width * length)
                    short_side_leftover = min(rect.width - width, rect.length - length)
                    score = (waste_score, short_side_leftover)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_choice = (rect_index, rect, width, length, rotated)

        if best_choice is None:
            failed.append(part)
            continue

        rect_index, rect, width, length, rotated = best_choice
        placed.append(
            PlacedPart(
                part_id=part.part_id,
                x=rect.x,
                y=rect.y,
                width=width,
                length=length,
                rotated=rotated,
            )
        )

        used_rect = free_rects.pop(rect_index)
        free_rects.extend(split_free_rect(used_rect, width, length, spacing))
        free_rects = prune_free_rects(free_rects)
        free_rects.sort(key=lambda r: (r.y, r.x))

    if placed:
        used_width = max(p.x + p.width for p in placed) + edge_clearance
        used_length = max(p.y + p.length for p in placed) + edge_clearance
    else:
        used_width = 0
        used_length = 0

    return placed, failed, used_width, used_length


def plot_layout(
    placed: List[PlacedPart],
    plate_width: float,
    plate_length: float,
    required_width: float,
    required_length: float,
    edge_clearance: float,
    global_grain: str,
):
    fig, ax = plt.subplots(figsize=(11, 7))

    plate_outline = plt.Rectangle((0, 0), plate_width, plate_length, fill=False, linewidth=2)
    ax.add_patch(plate_outline)

    if required_width > 0 and required_length > 0:
        required_outline = plt.Rectangle((0, 0), required_width, required_length, fill=False, linestyle="--", linewidth=2)
        ax.add_patch(required_outline)

    if edge_clearance > 0:
        clearance = plt.Rectangle(
            (edge_clearance, edge_clearance),
            max(plate_width - 2 * edge_clearance, 0),
            max(plate_length - 2 * edge_clearance, 0),
            fill=False,
            linestyle=":",
            linewidth=1,
        )
        ax.add_patch(clearance)

    for part in placed:
        rect = plt.Rectangle((part.x, part.y), part.width, part.length, alpha=0.35, linewidth=1.5, edgecolor="black")
        ax.add_patch(rect)
        label = f"{part.part_id}\n{part.width:g} x {part.length:g}"
        if part.rotated:
            label += "\nRotated"
        ax.text(
            part.x + part.width / 2,
            part.y + part.length / 2,
            label,
            ha="center",
            va="center",
            fontsize=8,
        )

    if global_grain != "No grain restriction":
        if global_grain == "Horizontal":
            ax.annotate(
                "Grain Direction",
                xy=(plate_width * 0.75, plate_length * 0.95),
                xytext=(plate_width * 0.25, plate_length * 0.95),
                arrowprops=dict(arrowstyle="->", linewidth=2),
                ha="center",
                va="center",
                fontsize=10,
            )
        else:
            ax.annotate(
                "Grain Direction",
                xy=(plate_width * 0.95, plate_length * 0.75),
                xytext=(plate_width * 0.95, plate_length * 0.25),
                arrowprops=dict(arrowstyle="->", linewidth=2),
                ha="center",
                va="center",
                fontsize=10,
                rotation=90,
            )

    ax.set_xlim(0, max(plate_width, required_width) * 1.05)
    ax.set_ylim(0, max(plate_length, required_length) * 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Plate Width / Horizontal Direction (in)")
    ax.set_ylabel("Plate Length / Vertical Direction (in)")
    ax.set_title("Plate Nest Layout")
    ax.grid(True, linewidth=0.3)
    return fig


def build_default_parts_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Part ID": "A",
                "Width": 20.0,
                "Length": 24.0,
                "Qty": 3,
                "Grain Dimension": "Width dimension follows grain",
                "Allow Rotation": False,
            },
            {
                "Part ID": "B",
                "Width": 20.0,
                "Length": 54.0,
                "Qty": 1,
                "Grain Dimension": "Width dimension follows grain",
                "Allow Rotation": False,
            },
        ]
    )


def main():
    st.set_page_config(page_title="Plate Nesting Optimizer", layout="wide")

    st.title("Plate Nesting Optimizer")
    st.caption("Version 1: rectangular parts, quantity support, spacing, edge clearance, yield, and grain-direction rules.")

    with st.sidebar:
        st.header("Plate Settings")
        plate_width = st.number_input("Plate width / horizontal direction (in)", min_value=1.0, value=96.0, step=1.0)
        plate_length = st.number_input("Plate length / vertical direction (in)", min_value=1.0, value=240.0, step=1.0)
        edge_clearance = st.number_input("Edge clearance (in)", min_value=0.0, value=1.0, step=0.25)
        spacing = st.number_input("Spacing between parts (in)", min_value=0.0, value=1.0, step=0.25)
        global_grain = st.selectbox("Plate grain direction", ["Horizontal", "Vertical", "No grain restriction"])

        st.divider()
        st.write("**Optimization Goal**")
        st.info("This version minimizes the occupied plate envelope while respecting spacing, edge clearance, and grain/rotation rules.")

    st.subheader("Part Input")
    st.write("Enter each unique rectangular part. Width is horizontal in the default orientation. Length is vertical in the default orientation.")

    if "parts_df" not in st.session_state:
        st.session_state.parts_df = build_default_parts_df()

    edited_df = st.data_editor(
        st.session_state.parts_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Part ID": st.column_config.TextColumn(required=True),
            "Width": st.column_config.NumberColumn(min_value=0.001, step=0.25, required=True),
            "Length": st.column_config.NumberColumn(min_value=0.001, step=0.25, required=True),
            "Qty": st.column_config.NumberColumn(min_value=1, step=1, required=True),
            "Grain Dimension": st.column_config.SelectboxColumn(
                options=["Width dimension follows grain", "Length dimension follows grain"],
                required=True,
            ),
            "Allow Rotation": st.column_config.CheckboxColumn(required=True),
        },
    )

    col_run, col_reset = st.columns([1, 1])
    with col_run:
        run = st.button("Nest Parts", type="primary")
    with col_reset:
        if st.button("Reset Example"):
            st.session_state.parts_df = build_default_parts_df()
            st.rerun()

    if not run:
        st.stop()

    parts: List[Part] = []
    errors = []

    for idx, row in edited_df.iterrows():
        if pd.isna(row.get("Part ID")) or str(row.get("Part ID")).strip() == "":
            continue
        try:
            parts.append(
                Part(
                    part_id=str(row["Part ID"]).strip(),
                    width=float(row["Width"]),
                    length=float(row["Length"]),
                    quantity=int(row["Qty"]),
                    grain_dimension=str(row["Grain Dimension"]),
                    allow_rotation=bool(row["Allow Rotation"]),
                )
            )
        except Exception as exc:
            errors.append(f"Row {idx + 1}: {exc}")

    if errors:
        for error in errors:
            st.error(error)
        st.stop()

    if not parts:
        st.warning("Enter at least one part.")
        st.stop()

    if 2 * edge_clearance >= plate_width or 2 * edge_clearance >= plate_length:
        st.error("Edge clearance is too large for this plate size.")
        st.stop()

    placed, failed, required_width, required_length = nest_parts(
        parts=parts,
        plate_width=plate_width,
        plate_length=plate_length,
        edge_clearance=edge_clearance,
        spacing=spacing,
        global_grain=global_grain,
    )

    total_part_area = sum(p.width * p.length * p.quantity for p in parts)
    full_plate_area = plate_width * plate_length
    required_plate_area = required_width * required_length if required_width and required_length else 0
    full_plate_utilization = total_part_area / full_plate_area if full_plate_area else 0
    required_utilization = total_part_area / required_plate_area if required_plate_area else 0
    scrap_area_required = required_plate_area - total_part_area if required_plate_area else 0

    st.subheader("Results")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Parts Placed", len(placed))
    metric_cols[1].metric("Parts Not Placed", len(failed))
    metric_cols[2].metric("Minimum Envelope", f'{required_width:.2f}" x {required_length:.2f}"')
    metric_cols[3].metric("Yield on Envelope", f"{required_utilization * 100:.1f}%")
    metric_cols[4].metric("Yield on Full Plate", f"{full_plate_utilization * 100:.1f}%")

    st.write(
        f"**Total part area:** {total_part_area:,.2f} sq in  |  "
        f"**Minimum envelope area:** {required_plate_area:,.2f} sq in  |  "
        f"**Envelope scrap:** {scrap_area_required:,.2f} sq in"
    )

    if failed:
        st.error("Some parts could not be placed on the selected plate.")
        failed_df = pd.DataFrame(
            [{"Part ID": f.part_id, "Width": f.width, "Length": f.length} for f in failed]
        )
        st.dataframe(failed_df, use_container_width=True)

    fig = plot_layout(
        placed=placed,
        plate_width=plate_width,
        plate_length=plate_length,
        required_width=required_width,
        required_length=required_length,
        edge_clearance=edge_clearance,
        global_grain=global_grain,
    )
    st.pyplot(fig)

    st.subheader("Placed Part Table")
    placed_df = pd.DataFrame(
        [
            {
                "Part ID": p.part_id,
                "X": round(p.x, 3),
                "Y": round(p.y, 3),
                "Width": round(p.width, 3),
                "Length": round(p.length, 3),
                "Rotated": p.rotated,
            }
            for p in placed
        ]
    )
    st.dataframe(placed_df, use_container_width=True)

    csv = placed_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Nest Layout CSV",
        data=csv,
        file_name="plate_nest_layout.csv",
        mime="text/csv",
    )

    st.subheader("Notes")
    st.markdown(
        """
        - This first version nests rectangular parts only.
        - Grain direction is controlled by the selected plate grain direction and each part's grain-following dimension.
        - If rotation is disabled or violates grain direction, the app keeps the part in its original orientation.
        - The dashed outline shows the minimum occupied material envelope inside the full plate.
        - Future versions can add true DXF import, irregular geometry nesting, and DXF export.
        """
    )


if __name__ == "__main__":
    main()
