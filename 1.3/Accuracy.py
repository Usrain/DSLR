import ast
import csv
import math
import sys


def sigmoid(z: float) -> float:
  if z < -500:
    return 0.0
  return 1.0 / (1.0 + math.exp(-z))


def load_thetas(filename: str):
  models = {}
  means = {}
  stds = {}

  with open(filename, mode="r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
      house = row["house"]
      bias = float(row["bias"])
      weights = ast.literal_eval(row["weight"])
      if not means:
        means = ast.literal_eval(row["mean"])
      if not stds:
        stds = ast.literal_eval(row["std"])
      models[house] = (weights, bias)

  return models, means, stds


def predict_row(row: dict, models: dict, means: dict, stds: dict) -> str:
  best_house = "Gryffindor"
  best_score = float("-inf")

  for house, (weights, bias) in models.items():
    score = bias
    for matiere, w in weights.items():
      raw = row.get(matiere, "")
      try:
        val = float(raw)
        if math.isnan(val) or stds[matiere] == 0:
          z = 0.0
        else:
          z = (val - means[matiere]) / stds[matiere]
      except (ValueError, TypeError):
        z = 0.0
      score += w * z

    if score > best_score:
      best_score = score
      best_house = house

  return best_house


def main():
  if len(sys.argv) != 3:
    print("usage: python eval_accuracy.py dataset_train.csv thetas.csv")
    sys.exit(1)

  dataset_path = sys.argv[1]
  thetas_path = sys.argv[2]

  models, means, stds = load_thetas(thetas_path)

  correct = 0
  total = 0

  with open(dataset_path, mode="r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
      expected = row.get("Hogwarts House", "").strip()
      if not expected:
        continue
      pred = predict_row(row, models, means, stds)
      total += 1
      if pred == expected:
        correct += 1

  if total == 0:
    print("Aucune ligne avec Hogwarts House trouvee.")
    return

  accuracy = (correct / total) * 100
  print(f"Accuracy : {accuracy:.2f}% ({correct}/{total})")


if __name__ == "__main__":
  main()