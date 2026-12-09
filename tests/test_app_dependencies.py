from pathlib import Path
import tomllib

from pip._internal.network.session import PipSession
from pip._internal.req.req_file import parse_requirements


def test_streamlit_requirements_include_shared_pdf_dependency():
    root = Path(__file__).resolve().parents[1]
    # Use pip's parser to verify relative includes, not just file contents.
    with PipSession() as session:
        app_requirements = {
            item.requirement
            for item in parse_requirements(str(root / "app" / "requirements.txt"), session=session)
        }
        shared_requirements = {
            item.requirement
            for item in parse_requirements(str(root / "requirements.txt"), session=session)
        }
    assert app_requirements == shared_requirements
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pdf_dependency = "pdfplumber==0.11.7"
    assert pdf_dependency in app_requirements
    assert pdf_dependency in project["project"]["dependencies"]
