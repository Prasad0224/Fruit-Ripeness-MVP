"""
evaluate_model.py
Standalone script to calculate model performance metrics (Accuracy, Confusion Matrix).
Run this to see how well the model is performing on the Fruits/Test set.
"""

import pandas as pd
from ripeness_analyzer import evaluate_on_test, FRUIT_EMOJIS, RIPENESS_EMOJIS, RIPENESS_DISPLAY

def run_evaluation():
    print("🚀 Evaluating model performance on test set...")
    f_rep, r_rep, f_cm, r_cm, f_labels, r_labels = evaluate_on_test()
    
    if f_rep is None:
        print("❌ Error: Test folder 'Fruits/Test/' not found.")
        return

    report = []
    report.append("# Model Performance Report\n")
    
    # Fruit Identification
    report.append("## 🍎 Fruit Identification Accuracy")
    f_rows = []
    for f, d in f_rep.items():
        f_rows.append({
            "Fruit": f"{FRUIT_EMOJIS.get(f,'🍑')} {f.capitalize()}",
            "Accuracy": f"{d['acc']:.1f}%",
            "Samples": d["total"]
        })
    f_df = pd.DataFrame(f_rows)
    report.append(f_df.to_markdown(index=False))
    
    # Ripeness Classification
    report.append("\n## 🟢 Ripeness Classification Accuracy")
    r_rows = []
    for r, d in r_rep.items():
        r_rows.append({
            "Ripeness": f"{RIPENESS_EMOJIS[r]} {RIPENESS_DISPLAY[r]}",
            "Accuracy": f"{d['acc']:.1f}%",
            "Samples": d["total"]
        })
    r_df = pd.DataFrame(r_rows)
    report.append(r_df.to_markdown(index=False))

    # Confusion Matrices
    report.append("\n## 📊 Confusion Matrices")
    report.append("### Fruit (Rows = True, Cols = Pred)")
    f_cm_df = pd.DataFrame({p: [f_cm.get(t, {}).get(p, 0) for t in f_labels] for p in f_labels}, index=f_labels)
    report.append(f_cm_df.to_markdown())

    report.append("\n### Ripeness (Rows = True, Cols = Pred)")
    r_cm_df = pd.DataFrame({p: [r_cm.get(t, {}).get(p, 0) for t in r_labels] for p in r_labels}, index=r_labels)
    report.append(r_cm_df.to_markdown())

    final_report = "\n".join(report)
    
    # Save to file
    with open("PERFORMANCE_REPORT.md", "w", encoding="utf-8") as f:
        f.write(final_report)
        
    print("✅ Evaluation complete!")
    print("📄 Results saved to 'PERFORMANCE_REPORT.md'")
    print(f"\nOverall Fruit Accuracy: {sum(d['correct'] for d in f_rep.values()) / max(sum(d['total'] for d in f_rep.values()), 1) * 100:.1f}%")

if __name__ == "__main__":
    run_evaluation()
