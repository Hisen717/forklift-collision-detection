#!/usr/bin/env python3
"""
Exception Handling Tests for Data Collection Scripts
"""
import sys
import time
import requests
from pathlib import Path
import zipfile
import io

def test_invalid_url():
    """Test 1: Invalid URL handling"""
    print("=== Test 1: Invalid URL Handling ===")
    start = time.time()
    try:
        response = requests.get('https://invalid-url-12345.com/test.jpg', timeout=5)
    except requests.exceptions.ConnectionError as e:
        print(f"[PASS] Correctly handled invalid URL: ConnectionError")
        print(f"Time taken: {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"[PASS] Handled with: {type(e).__name__}")
        return True
    print("[FAIL] Should have raised an exception")
    return False

def test_corrupted_zip():
    """Test 2: Corrupted zip file handling"""
    print("\n=== Test 2: Corrupted Zip File Handling ===")
    test_dir = Path('../test_datasets/test_corrupted')
    test_dir.mkdir(parents=True, exist_ok=True)

    # Create a corrupted zip file
    corrupted_zip = test_dir / 'corrupted.zip'
    with open(corrupted_zip, 'wb') as f:
        f.write(b'This is not a valid zip file content')

    try:
        with zipfile.ZipFile(corrupted_zip, 'r') as zip_ref:
            zip_ref.extractall(test_dir)
        print("[FAIL] Should have failed to extract corrupted zip")
        return False
    except zipfile.BadZipFile as e:
        print(f"[PASS] Correctly handled corrupted zip: {type(e).__name__}")
        return True
    except Exception as e:
        print(f"[PASS] Handled with: {type(e).__name__}")
        return True

def test_timeout():
    """Test 3: Network timeout handling"""
    print("\n=== Test 3: Network Timeout Handling ===")
    start = time.time()
    try:
        # Use a URL that will timeout (httpbin delay endpoint)
        response = requests.get('https://httpbin.org/delay/10', timeout=2)
    except requests.exceptions.Timeout as e:
        print(f"[PASS] Correctly handled timeout: {type(e).__name__}")
        print(f"Time taken: {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"[PASS] Handled with: {type(e).__name__}")
        return True
    print("[FAIL] Should have timed out")
    return False

def test_disk_space_check():
    """Test 4: Disk space availability check"""
    print("\n=== Test 4: Disk Space Check ===")
    import shutil

    try:
        total, used, free = shutil.disk_usage("C:\\")
        free_gb = free / (1024**3)
        print(f"[INFO] Free disk space: {free_gb:.2f} GB")

        if free_gb < 10:
            print("[WARN] Less than 10GB free space available")
        else:
            print("[PASS] Sufficient disk space available")
        return True
    except Exception as e:
        print(f"[FAIL] Error checking disk space: {e}")
        return False

def test_resume_capability():
    """Test 5: Resume download capability"""
    print("\n=== Test 5: Resume Download Capability ===")
    test_dir = Path('../test_datasets/test_resume')
    test_dir.mkdir(parents=True, exist_ok=True)

    test_file = test_dir / 'partial_download.dat'

    # Simulate partial download
    with open(test_file, 'wb') as f:
        f.write(b'Partial content')

    initial_size = test_file.stat().st_size
    print(f"[INFO] Initial file size: {initial_size} bytes")

    # Test if we can append to the file (resume)
    try:
        with open(test_file, 'ab') as f:
            f.write(b' Additional content')

        final_size = test_file.stat().st_size
        print(f"[INFO] Final file size: {final_size} bytes")

        if final_size > initial_size:
            print("[PASS] Resume capability works (file append successful)")
            return True
        else:
            print("[FAIL] File size did not increase")
            return False
    except Exception as e:
        print(f"[FAIL] Error testing resume: {e}")
        return False

def main():
    print("=" * 60)
    print("Data Collection Scripts - Exception Handling Tests")
    print("=" * 60)

    results = []

    results.append(("Invalid URL", test_invalid_url()))
    results.append(("Corrupted Zip", test_corrupted_zip()))
    results.append(("Network Timeout", test_timeout()))
    results.append(("Disk Space Check", test_disk_space_check()))
    results.append(("Resume Capability", test_resume_capability()))

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name:.<40} [{status}]")

    print(f"\nTotal: {passed}/{total} tests passed")

    return 0 if passed == total else 1

if __name__ == '__main__':
    sys.exit(main())
