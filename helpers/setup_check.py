"""
Setup checker for the ML course.
Run: python helpers/setup_check.py
"""

import sys

def check(name, fn):
    try:
        result = fn()
        print(f"  [OK]  {name}" + (f" ({result})" if result else ""))
        return True
    except Exception as e:
        print(f"  [FAIL] {name} — {e}")
        return False

print()
print("Checking your environment...")
print()

results = []

results.append(check("Python >= 3.9", lambda: (
    f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 9) else (_ for _ in ()).throw(Exception("Need Python 3.9+"))
)))

results.append(check("numpy", lambda: (
    __import__("numpy").__version__
)))

results.append(check("matplotlib", lambda: (
    __import__("matplotlib").__version__
)))

results.append(check("scikit-learn", lambda: (
    __import__("sklearn").__version__
)))

results.append(check("nbformat", lambda: (
    __import__("nbformat").__version__
)))

results.append(check("torch (PyTorch)", lambda: (
    __import__("torch").__version__
)))

results.append(check("torchvision", lambda: (
    __import__("torchvision").__version__
)))

results.append(check("jupyter", lambda: (
    __import__("jupyter_core").__version__
)))

print()

if all(results):
    print("Everything looks good! Run: python create_course.py")
    print("Then launch: jupyter notebook")
else:
    n_failed = results.count(False)
    print(f"{n_failed} check(s) failed. Run: pip install -r requirements.txt")
    print("Then run this script again.")

print()
