"""Build and validate a standalone author-review archive; never a submission."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

SOURCES = (
    'main.tex', 'paper1_contrasts.pdf', 'paper1_harm_utility.pdf',
    'paper1_seed_calibration.pdf', 'paper1_expanded_summary.pdf', 'paper1_operating_points.pdf',
    'highlights.txt', 'cover_letter_draft.md', 'supplementary_methods.md',
    'citation_rights_ledger.md', 'referee_review_and_author_checklist.md',
)

def package(source, output):
    source, output = source.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tex = (source / 'main.tex').read_text(encoding='utf-8')
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S).group(1)
    words = len(abstract.split())
    keywords = re.search(r'\\begin\{keyword\}(.*?)\\end\{keyword\}', tex, re.S).group(1).split(r'\sep')
    highlights = [line for line in (source / 'highlights.txt').read_text(encoding='utf-8').splitlines() if line.strip()]
    if not (words <= 250 and 1 <= len(keywords) <= 6 and 3 <= len(highlights) <= 5 and all(len(h) <= 85 for h in highlights)):
        raise ValueError('CEP abstract/keyword/highlight limits exceeded')
    sha = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in SOURCES:
            shutil.copyfile(source / name, stage / name)
        (stage / 'README_AUTHOR_REVIEW.txt').write_text(
            'AUTHOR REVIEW ONLY — not for submission. See referee_review_and_author_checklist.md.\n'
            'Build in this directory: latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex\n'
            'All five referenced vector figures are included. No raw benchmark data.\n'
            f'Producing Git commit: {sha}\n', encoding='utf-8')
        subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], cwd=stage, check=True)
        log = (stage / 'main.log').read_text(encoding='utf-8', errors='replace')
        if re.search(r'There were undefined references|Citation .* undefined|Reference .* undefined|Missing character:', log):
            raise ValueError('Unresolved references or characters in standalone build')
        pdf = stage / 'main.pdf'
        info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
        pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
        if not 1 <= pages <= 20:
            raise ValueError(f'CEP page limit: {pages}')
        renders = output / 'page-renders'
        renders.mkdir()
        subprocess.run(['pdftoppm', '-r', '120', '-png', str(pdf), str(renders / 'page')], check=True)
        if len(list(renders.glob('page-*.png'))) != pages:
            raise ValueError('Missing page renders')
        subprocess.run(['pdftotext', '-layout', str(pdf), str(output / 'manuscript-layout.txt')], check=True)
        warnings = [line for line in log.splitlines() if re.search(r'Overfull \\[hv]box|Font Warning', line)]
        manifest = {
            'git_commit': sha, 'status': 'author-review; not submission-ready',
            'pages': pages, 'abstract_whitespace_words': words, 'keywords': len(keywords),
            'highlight_lengths': [len(h) for h in highlights], 'layout_warnings': warnings,
            'human_visual_verification': 'pending', 'sha256': {},
        }
        included = (*SOURCES, 'README_AUTHOR_REVIEW.txt', 'main.pdf')
        for name in included:
            manifest['sha256'][name] = hashlib.sha256((stage / name).read_bytes()).hexdigest()
        (stage / 'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        shutil.copyfile(pdf, output / 'MICoRe_Paper1_CEP_Author_Review.pdf')
        shutil.copyfile(stage / 'main.log', output / 'main.log')
        shutil.copyfile(stage / 'PACKAGE_MANIFEST.json', output / 'PACKAGE_MANIFEST.json')
        with zipfile.ZipFile(output / 'MICoRe_Paper1_CEP_Author_Review_LaTeX.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in (*included, 'PACKAGE_MANIFEST.json'):
                archive.write(stage / name, name)
        print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package(args.source, args.output)
