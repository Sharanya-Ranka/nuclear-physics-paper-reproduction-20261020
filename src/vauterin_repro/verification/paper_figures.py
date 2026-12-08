"""Extract the figures of the paper from its PDF (the HAL version, cea-05115470v1).

The PDF embeds every plot as one raster image. ``FIGURE_IMAGES`` maps (page, index of
the image on that page) to a figure name; the mapping was checked by eye once and is
fixed. ``vrepro verify`` extracts them into ``reference/paper_figures/`` if they are not
there yet, so the paper's figures can be shown next to the reproduced ones.
"""

from pathlib import Path

from loguru import logger as log
from pypdf import PdfReader

# (page number, image index on the page) -> file name (without extension)
FIGURE_IMAGES: dict[tuple[int, int], str] = {
    (5, 0): "fig01_rmse_libraries",
    (5, 1): "fig02_endf_chart",
    (5, 2): "fig02_jendl_chart",
    (8, 0): "fig03_Ni-60",
    (8, 1): "fig03_Pb-208",
    (8, 2): "fig04_Si-30",
    (8, 3): "fig04_U-233",
    (9, 0): "fig05_losses_V-51",
    (9, 1): "fig06_constraints_V-51",
    # the caption says "histograms", the images are scatter plots versus A
    (10, 0): "fig07_ln_r2_vs_A",
    (10, 1): "fig07_rmse_vs_A",
    (12, 0): "fig08_isotope_split",
    (13, 0): "fig09_learning_curve",
    (13, 1): "fig10_validation_scatter",
    (15, 0): "fig11_shap_summary",
    (17, 0): "fig12_Sc-45",
    (17, 1): "fig12_Mn-55",
    (17, 2): "fig12_Cu-65",
    (17, 3): "fig12_Pb-208",
    (19, 0): "fig13_Y-87",
    (19, 1): "fig13_Y-88",
    (19, 2): "fig13_Y-89",
    (19, 3): "fig13_Y-90",
    (19, 4): "fig13_Y-91",
    (19, 5): "fig13_Y-92",
    (20, 0): "fig14_U-235",
    (20, 1): "fig14_U-238",
    # the order on the page differs from the caption's order (checked by eye)
    (21, 0): "fig15_Pu-240",
    (21, 1): "fig15_Am-243",
    (21, 2): "fig15_Cm-247",
    (21, 3): "fig15_Pa-231",
    (23, 0): "fig16_I-137",
    (23, 1): "fig16_Rb-94",
}


def extract_paper_figures(pdf: Path, out_dir: Path) -> dict[str, Path]:
    """Write every mapped figure of ``pdf`` as PNG into ``out_dir``; returns name -> path.

    Already extracted figures are not rewritten. A missing PDF is not an error: the
    verification report then simply has no paper images.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem: p for p in out_dir.glob("fig*.png")}
    if len(existing) >= len(FIGURE_IMAGES):
        log.debug("Paper figures already extracted in {}", out_dir)
        return existing
    if not pdf.is_file():
        log.warning("Paper PDF not found at {}: the report will lack the paper's figures", pdf)
        return existing
    reader = PdfReader(pdf)
    written: dict[str, Path] = {}
    for (page_no, index), name in FIGURE_IMAGES.items():
        images = reader.pages[page_no - 1].images
        if index >= len(images):
            log.error(
                "Page {} has {} images, expected index {} ({})", page_no, len(images), index, name
            )
            continue
        path = out_dir / f"{name}.png"
        images[index].image.convert("RGB").save(path)
        written[name] = path
        log.debug("Extracted {} from page {} -> {}", name, page_no, path)
    log.info("Extracted {} figures of the paper into {}", len(written), out_dir)
    return written
