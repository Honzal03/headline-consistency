def test_package_imports():
    import consistency
    import consistency.data  # noqa: F401

    assert consistency.__version__
