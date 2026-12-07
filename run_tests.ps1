# 跑全部单元测试，与 CI 使用的命令一致。
uv run python -m unittest discover -s tests -p "test_*.py"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Tests failed"
    exit 1
}
