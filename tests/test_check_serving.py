from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from finguard.api.app import create_app
from scripts import check_serving
from test_api import serving_dir  # noqa: F401 (shared pytest fixture)


@pytest.fixture
def check_data(serving_dir):
    root = serving_dir.parents[1]
    path = serving_dir / "transactions.parquet"
    nodes = pd.read_parquet(path)
    # Extend the step 36 unlabelled transaction to cover the rest of the test window.
    extra = pd.concat([nodes.iloc[[-1]]] * 13, ignore_index=True).assign(
        tx_id=range(51, 64), time_step=range(37, 50)
    )
    pd.concat([nodes, extra], ignore_index=True).to_parquet(path, index=False)

    reports = root / "reports"
    reports.mkdir()
    pd.DataFrame({
        "run": "E05",
        "seed": 42,
        "time_step": range(35, 50),
        # The step 35 fixtures have one true alert, one false alert and one unknown alert.
        "illicit": [1] + [0] * 14,
        "f1": [2 / 3] + [None] * 14,
    }).to_csv(reports / "final_test_by_step.csv", index=False)
    return root, path


@pytest.fixture
def check_api(check_data, monkeypatch):
    root, path = check_data
    with TestClient(create_app(path.parent)) as client:
        def open_test_url(request, *, timeout):
            assert request.full_url.startswith(str(client.base_url) + "/")
            response = client.request(
                request.get_method(), request.selector, content=request.data,
                headers=dict(request.header_items()),
            )
            response.raise_for_status()
            return BytesIO(response.content)

        monkeypatch.setattr(check_serving, "urlopen", open_test_url)
        yield ["--url", str(client.base_url)], root, path


def test_check_serving_matches_api_and_report(check_api, capsys):
    argv, root, _ = check_api
    check_serving.main(argv, root=root)
    output = capsys.readouterr().out
    assert "/predict recomputed 18 scores" in output
    assert "alerts of all 15 time steps give the F1 in the test report" in output


def test_check_serving_rejects_changed_score(check_api, capsys):
    argv, root, path = check_api
    nodes = pd.read_parquet(path)
    nodes.loc[nodes["tx_id"].eq(10), "score"] -= 0.01
    nodes.to_parquet(path, index=False)

    with pytest.raises(SystemExit) as error:
        check_serving.main(argv, root=root)
    assert error.value.code == 1
    assert "/predict scores differ for 1 of 18 transactions" in capsys.readouterr().err
