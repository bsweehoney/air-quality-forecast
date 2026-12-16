import os
import boto3
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

engine = create_engine(
    f"postgresql+psycopg2://postgres:{os.getenv('PG_PASSWORD')}@localhost:1245/postgres"
)

ROLLING_AVG = """
SELECT city, timestamp, aqi,
       ROUND(AVG(aqi) OVER (
           PARTITION BY city ORDER BY timestamp
           ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
       )::numeric, 2) AS rolling_24h_avg
FROM air_quality
ORDER BY city, timestamp
LIMIT 10
"""

RANK_WORST = """
SELECT city,
       ROUND(AVG(aqi)::numeric, 2) AS avg_aqi,
       RANK() OVER (ORDER BY AVG(aqi) DESC) AS worst_rank
FROM air_quality
GROUP BY city
ORDER BY worst_rank
"""

def run_sql():
    print("Rolling 24h average (sample):")
    print(pd.read_sql(ROLLING_AVG, engine))
    print("\nCities ranked worst to best:")
    print(pd.read_sql(RANK_WORST, engine))

def set_lifecycle_rule():
    s3 = boto3.client(
        "s3", endpoint_url="http://localhost:4566",
        aws_access_key_id="test", aws_secret_access_key="test",
        region_name="us-east-1",
    )
    s3.put_bucket_lifecycle_configuration(
        Bucket="air-quality-data",
        LifecycleConfiguration={"Rules": [{
            "ID": "expire-old-partitions",
            "Status": "Enabled",
            "Filter": {"Prefix": "year="},
            "Expiration": {"Days": 365},
        }]},
    )
    print("\nLifecycle rule:",
          s3.get_bucket_lifecycle_configuration(Bucket="air-quality-data")["Rules"])

if __name__ == "__main__":
    run_sql()
    set_lifecycle_rule()