from integration.staging_paths import normalize_staging_paths


def test_relocated_staging_rebinds_paths_preserving_credentials_and_container_paths(tmp_path):
    folder = tmp_path / '.cache/rag-staging'
    folder.mkdir(parents=True)
    env = folder / 'runtime.env'
    env.write_text('RAG_RUNTIME=D:/old/repo/.cache/rag-staging\nJWT_SECRET=unchanged-secret\nRAG_API_CA_FILE=/run/rag-tls/ca.pem\n', encoding='utf-8')
    assert normalize_staging_paths(tmp_path) == 1
    result = env.read_text()
    assert 'RAG_RUNTIME=' + (tmp_path / '.cache/rag-staging').as_posix() in result
    assert 'JWT_SECRET=unchanged-secret' in result
    assert 'RAG_API_CA_FILE=/run/rag-tls/ca.pem' in result
    assert normalize_staging_paths(tmp_path) == 0
