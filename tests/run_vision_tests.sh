#!/bin/bash
# Run Vision Module Tests

echo "========================================="
echo "Vision Module Test Suite"
echo "========================================="

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Test results
FAILED=0

echo ""
echo "1. Running Unit Tests..."
echo "-----------------------------------------"
pytest tests/unit/test_detection.py -v
if [ $? -ne 0 ]; then FAILED=1; fi

pytest tests/unit/test_collision_detection.py -v
if [ $? -ne 0 ]; then FAILED=1; fi

pytest tests/unit/test_camera_sync.py -v
if [ $? -ne 0 ]; then FAILED=1; fi

pytest tests/unit/test_performance.py -v -s
if [ $? -ne 0 ]; then FAILED=1; fi

echo ""
echo "2. Running Integration Tests..."
echo "-----------------------------------------"
pytest tests/integration/test_vision_api.py -v
if [ $? -ne 0 ]; then FAILED=1; fi

echo ""
echo "3. Generating Coverage Report..."
echo "-----------------------------------------"
pytest tests/unit tests/integration \
  --cov=vision \
  --cov-report=html \
  --cov-report=term-missing

echo ""
echo "========================================="
if [ $FAILED -eq 0 ]; then
  echo -e "${GREEN}All tests passed!${NC}"
else
  echo -e "${RED}Some tests failed!${NC}"
fi
echo "========================================="

exit $FAILED
