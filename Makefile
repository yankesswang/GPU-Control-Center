.PHONY: up down logs test test-mcp demo benchmark
up:
	./scripts/start.sh
down:
	./scripts/stop.sh
logs:
	docker compose logs -f --tail=100
# Stage current source outside the live app; tests create isolated PostgreSQL schemas.
TEST_ROOT ?= /tmp/gcc-repo-tests
test:
	# Start from an empty directory so deleted or renamed modules cannot linger and mask import errors.
	docker compose exec -T api rm -rf $(TEST_ROOT)
	docker compose exec -T api mkdir -p $(TEST_ROOT) $(TEST_ROOT)/mcp-package
	docker compose cp backend/. api:$(TEST_ROOT)
	docker compose cp mcp-package/src api:$(TEST_ROOT)/mcp-package/
	docker compose exec -T -e PYTHONPATH=$(TEST_ROOT):$(TEST_ROOT)/mcp-package/src api pytest -q $(TEST_ROOT)/tests
test-mcp:
	docker compose exec -T mcp python tests/smoke_mcp.py
demo:
	./scripts/demo.sh
benchmark:
	python3 scripts/benchmark_contention.py
