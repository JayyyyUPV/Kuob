r"""
Phase 5 (part 2) - Score the rules, and compare them to a decision tree.

Run:  .venv\Scripts\python.exe extract_features.py   (videos -> numbers)
      .venv\Scripts\python.exe train.py

What it does:
1. Loads recordings\features.csv and splits it into sessions.
2. Rules on EVERY session: each session's straight baseline (its first 10 s,
   first 2 s discarded) + the same check_posture() main.py uses.
3. Rules vs tree, only on older sessions that also have a slouch step
   (the tree needs it):
   - normalizes every labeled frame with that session's calibration:
     (live - straight) / (slouch - straight)  ->  0 = straight, 1 = slouch
     (shoulder width, tilt and height use fixed units - see normalize())
   - per held-out session: trains a tree on all OTHER sessions, tests it on
     the held-out one (repeat for every session) - like a brand-new user.
4. Prints accuracy, F1 and confusion matrices, and saves a picture.

The tree is NOT saved: the app uses only the rules (they did better on a
held-out session, and the live calibration no longer has a slouch step).
"""

import csv
import os
import sys

import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

from calibration import baseline_from, is_separated, normalize
from config import CONFUSION_MATRIX_PATH, FEATURES_PATH
from detection import check_posture
from pose import FEATURE_NAMES

LABELS = ["good", "bad"]


def load_sessions():
    """Returns {session: {"straight": [(t, f)], "slouch": [(t, f)], "labeled": [(label, f)]}}."""
    sessions = {}
    with open(FEATURES_PATH, newline="") as f:
        for row in csv.DictReader(f):
            s = sessions.setdefault(int(row["session"]),
                                    {"straight": [], "slouch": [], "labeled": []})
            features = {name: float(row[name]) for name in FEATURE_NAMES}
            if row["phase"] in ("straight", "slouch"):
                s[row["phase"]].append((float(row["t"]), features))
            else:
                s["labeled"].append((row["phase"], features))
    return sessions


def report(title, y_true, y_pred):
    print(f"\n=== {title} ===")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.3f}")
    print(f"F1 (bad) : {f1_score(y_true, y_pred, pos_label='bad'):.3f}")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print("Confusion matrix (rows = true, columns = predicted):")
    print("              pred good  pred bad")
    print(f"  true good   {cm[0][0]:9d}  {cm[0][1]:8d}")
    print(f"  true bad    {cm[1][0]:9d}  {cm[1][1]:8d}")


def main():
    if not os.path.exists(FEATURES_PATH):
        sys.exit(f"No {FEATURES_PATH} yet. Record clips in main.py (G / B / N), "
                 "then run extract_features.py.")

    all_y, all_rule = [], []                  # rules on every session
    X, y, groups, rule_pred = [], [], [], []  # rules vs tree (sessions with a slouch step)
    for sid, s in sorted(load_sessions().items()):
        # Calibrate this session from its own straight step
        straight = baseline_from(s["straight"])
        if straight is None:
            print(f"Skipping session {sid}: no straight calibration.")
            continue
        slouch = baseline_from(s["slouch"]) if s["slouch"] else None
        in_comparison = slouch is not None and is_separated(straight, slouch)

        for label, features in s["labeled"]:
            # Rules compare against the straight baseline, as in the live app
            problems = check_posture(features, features["nose_y"], straight)
            all_y.append(label)
            all_rule.append("bad" if problems else "good")
            if in_comparison:
                n = normalize(features, straight, slouch)
                X.append([n[name] for name in FEATURE_NAMES])
                y.append(label)
                groups.append(sid)
                rule_pred.append(all_rule[-1])

    if not all_y:
        sys.exit("No labeled frames - record clips in main.py (G / B / N).")
    report(f"Rules on every session ({len(all_y)} frames)", all_y, all_rule)

    # The comparison needs at least 2 sessions (train on one, test on the other)
    session_ids = sorted(set(groups))
    print(f"\nRules vs tree: {len(y)} labeled frames from {len(session_ids)} sessions "
          "with a slouch step")
    for sid in session_ids:
        labels = [label for label, g in zip(y, groups) if g == sid]
        print(f"  session {sid}: {labels.count('good')} good, {labels.count('bad')} bad")
    if len(session_ids) < 2:
        sys.exit("Need at least 2 sessions with a slouch step for the tree comparison.")
    if any(y.count(label) == 0 for label in LABELS):
        sys.exit("Need both good (G) and bad (B) frames.")

    # --- Tree, evaluated per held-out session ---
    tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    tree_pred = cross_val_predict(tree, X, y, groups=groups, cv=LeaveOneGroupOut())

    report("Rules (same sessions as the tree)", y, rule_pred)
    report("Tree (each session held out)", y, tree_pred)

    print("\nAccuracy per held-out session:")
    print("  session   rules    tree")
    for sid in session_ids:
        idx = [i for i, g in enumerate(groups) if g == sid]
        true = [y[i] for i in idx]
        print(f"  {sid:7d}   {accuracy_score(true, [rule_pred[i] for i in idx]):.3f}"
              f"   {accuracy_score(true, [tree_pred[i] for i in idx]):.3f}")

    # --- What a tree trained on all these sessions looks like (not saved) ---
    tree.fit(X, y)
    print("\nWhat the tree learned (0 = your straight posture, 1 = your slouch):")
    print(export_text(tree, feature_names=[name + " (norm)" for name in FEATURE_NAMES]))

    # Confusion matrices picture for the presentation
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, title, pred in [(axes[0], "Rules", rule_pred), (axes[1], "Tree", tree_pred)]:
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=LABELS, ax=ax, colorbar=False)
        ax.set_title(f"{title}\nF1 = {f1_score(y, pred, pos_label='bad'):.2f}")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=120)
    print(f"Saved {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
