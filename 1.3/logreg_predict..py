import math
import sys
import csv
import ast
import csv


def load_thetas(filename: str):
  models = {}
  means = {}
  stds = {}

  with open(filename, mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for row in reader:
      house = row["house"]
      bias = float(row["bias"])
      weights = ast.literal_eval(row["weight"])
      if not means:
        means = ast.literal_eval(row["mean"])
      if not stds:
        stds = ast.literal_eval(row["std"])

      models[house] = (weights, bias)

  return models, means, stds


def sigmoid(z: float) -> float:
  if z < -500:
    return 0.0
  return 1.0 / (1.0 + math.exp(-z))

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
        print("usage: python predict.py dataset_test.csv thetas.csv")
        sys.exit(1)

    try :
        models, means, stds = load_thetas(sys.args[2])
    except:
       print("error with thetas files")
       return
    with (open(sys.argv[1], mode="r", encoding="utf-8") as infile, open("houses.csv", mode="w", newline="", encoding="utf-8") as outfile):
        reader = csv.DictReader(infile)
        writer = csv.writer(outfile)
        writer.writerow(["Index", "Hogwarts House"])

        for idx, row in enumerate(reader):
            index_val = row.get("Index", idx)
            house = predict_row(row, models, means, stds)
            writer.writerow([index_val, house])
        print("saved houses.csv !")


if (__name__ == "__main__"):
    main()