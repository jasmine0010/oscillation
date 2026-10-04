"""PNG/PDF exports from a fixed 7.2-inch canvas; no font or page resizing."""
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image

WIDTH_INCHES = 7.2
DPI = 300
DEFAULT_FORMATS = ('png', 'pdf')


def publish_bytes(path, content):
    """Create beside the destination so Windows inherits its readable ACL.

    A restrictive tempfile moved from a private staging folder can otherwise
    remain unreadable to the desktop user despite being a valid PNG/PDF.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.partial')
    try:
        with temporary.open('wb') as stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_figure(fig, stem, *, formats=DEFAULT_FORMATS):
    """Save the existing fixed-width canvas directly at 300 DPI."""
    stem = Path(stem)
    paths = {}
    for extension in formats:
        buffer = BytesIO()
        fig.savefig(buffer, format=extension, dpi=DPI, facecolor='white')
        if extension == 'png':
            with Image.open(buffer) as image:
                rgb = BytesIO()
                image.convert('RGB').save(rgb, format='PNG', dpi=(DPI, DPI))
                content = rgb.getvalue()
        else:
            content = buffer.getvalue()
        path = stem.parent / (stem.name + '.' + extension)
        publish_bytes(path, content)
        paths[extension] = path
    return paths
