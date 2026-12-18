import concurrent.futures
import json
import re
import urllib.request


def read(service):
    url = f"https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/{service}/current/ap-southeast-2/index.json"
    with urllib.request.urlopen(url, timeout=35) as response:
        doc = json.load(response)
    for sku, entry in doc["terms"]["OnDemand"].items():
        usage = doc["products"][sku]["attributes"]["usagetype"]
        if re.search(
            r"-(Lambda-GB-Second|Request|Requests|ApiGatewayHttpRequest|ReadRequestUnits|WriteRequestUnits|TimedStorage-ByteHrs|TimedStorage-ByteHours|DataProcessing-Bytes|Storage-ByteHrs|DataTransfer-Out-Bytes|Requests-Tier[12])$",
            usage,
        ):
            for term in entry.values():
                for dimension in term["priceDimensions"].values():
                    if dimension["beginRange"] == "0":
                        print(
                            service,
                            usage,
                            dimension["pricePerUnit"]["USD"],
                            dimension["unit"],
                        )


with concurrent.futures.ThreadPoolExecutor(3) as pool:
    for future in [
        pool.submit(read, name)
        for name in [
            "AWSLambda",
            "AmazonApiGateway",
            "AmazonDynamoDB",
            "AmazonECR",
            "AmazonCloudWatch",
            "AmazonS3",
            "AWSDataTransfer",
        ]
    ]:
        if future.exception():
            print(future.exception())
