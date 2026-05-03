import sys
import os
import json

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router.supervisor import route_question

def evaluate_router():
    # Path to evaluation dataset
    json_path = os.path.join(os.path.dirname(__file__), "eval_questions.json")

    # Load manually labeled test set
    with open(json_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    total = len(test_data)
    correct = 0
    class_stats = {}

    print("=" * 60)
    print("Router Module - Manual Labeled Evaluation Set Precision Report")
    print("=" * 60)

    # Process each test question
    for i, item in enumerate(test_data):
        print(f"\nProcessing question {i+1}/{len(test_data)}")
        # Check if required keys exist
        if "question" not in item or "true_label" not in item:
            print(f"⚠️  Skipping invalid item: missing 'question' or 'true_label' - {item}")
            continue

        question = item["question"]
        true_label = item["true_label"]
        print(f"Question: {question}")

        # 关键修复：从 RouteResult 对象中取出 category
        result = route_question(question)
        pred_label = result.category
        print(f"Predicted: {pred_label} | True Label: {true_label}")

        # Update global counters
        if pred_label == true_label:
            correct += 1

        # Update per-class counters
        if true_label not in class_stats:
            class_stats[true_label] = {"pred": 0, "right": 0}
        class_stats[true_label]["pred"] += 1
        if pred_label == true_label:
            class_stats[true_label]["right"] += 1

    # Print overall accuracy
    print("\n" + "=" * 60)
    print(f"Total Test Samples: {total} | Correct Predictions: {correct} | Overall Accuracy: {correct / total * 100:.2f}%")
    print("=" * 60)

    # Print per-class precision
    print("\nPer-Class Precision:")
    print("-" * 60)
    for cls, stat in class_stats.items():
        pred_cnt = stat["pred"]
        right_cnt = stat["right"]
        precision = right_cnt / pred_cnt if pred_cnt != 0 else 0.0
        print(f"{cls:12s} | Predicted: {pred_cnt} | Correct: {right_cnt} | Precision: {precision:.2%}")
    print("=" * 60)

if __name__ == "__main__":
    evaluate_router()