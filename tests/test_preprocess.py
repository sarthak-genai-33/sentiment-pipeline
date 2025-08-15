from src.train import build_pipeline

def test_build_pipeline():
    pipe = build_pipeline()
    assert pipe is not None
