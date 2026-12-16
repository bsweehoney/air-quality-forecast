import io
import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BUCKET = "air-quality-data"

s3 = boto3.client(
    "s3", endpoint_url="http://localhost:4566",
    aws_access_key_id="test", aws_secret_access_key="test",
    region_name="us-east-1",
)

df = pd.read_csv("data/air_quality_export.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

existing = [b["Name"] for b in s3.list_buckets()["Buckets"]]
if BUCKET not in existing:
    s3.create_bucket(Bucket=BUCKET)
    print(f"Created bucket: {BUCKET}")

dates = df["timestamp"].dt.date.unique()
for date in dates:
    day_df = df[df["timestamp"].dt.date == date]
    key = f"year={date.year}/month={date.month:02d}/day={date.day:02d}/air_quality.parquet"
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(day_df), buf)
    s3.put_object(Bucket=BUCKET, Key=key, Body=buf.getvalue())

print(f"Done! Uploaded {len(dates)} date partitions")