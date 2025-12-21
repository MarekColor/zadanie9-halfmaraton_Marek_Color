import os
from dotenv import load_dotenv
import boto3

load_dotenv()

session = boto3.session.Session()
client = session.client(
    "s3",
    region_name=os.getenv("DO_SPACES_REGION"),
    endpoint_url=os.getenv("DO_SPACES_ENDPOINT"),
    aws_access_key_id=os.getenv("DO_SPACES_KEY"),
    aws_secret_access_key=os.getenv("DO_SPACES_SECRET"),
)

bucket = os.getenv("DO_SPACES_BUCKET")

response = client.list_objects_v2(Bucket=bucket)

print(f"Pliki w bucketcie '{bucket}':")
for obj in response.get("Contents", []):
    print(" -", obj["Key"])
