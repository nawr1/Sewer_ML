from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="data/filter")
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spark = SparkSession.builder.appName("SewerML_Split").getOrCreate()
    df = spark.read.csv(args.csv, header=True, inferSchema=True)
    train_df, valid_df = df.randomSplit([1.0 - args.val_size, args.val_size], seed=args.seed)
    train_output = os.path.join(args.out_dir, "train_split_spark")
    valid_output = os.path.join(args.out_dir, "valid_split_spark")

    train_df.coalesce(1).write.csv(train_output, header=True, mode="overwrite")
    valid_df.coalesce(1).write.csv(valid_output, header=True, mode="overwrite")

    print(f"Train count: {train_df.count()}")
    print(f"Valid count: {valid_df.count()}")
    spark.stop()

if __name__ == "__main__":
    main()