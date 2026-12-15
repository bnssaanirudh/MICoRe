from pathlib import Path
import fitz
root=Path(__file__).resolve().parent
dst=root/'paper_figures';dst.mkdir(exist_ok=True)
for path in sorted((root/'figures').glob('*.pdf')):
    with fitz.open(path) as d:
        pg=d[0]; w,h=pg.rect.width,pg.rect.height
        pg.set_cropbox(fitz.Rect(.012*w,.105*h,.988*w,.865*h))
        d.save(dst/path.name,garbage=4,deflate=True)
        pg.get_pixmap(dpi=300,alpha=False).save(dst/(path.stem+'.png'))
