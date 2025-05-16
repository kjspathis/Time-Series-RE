from datasets import load_from_disk
import os 


current_directory = os.getcwd()
if current_directory.endswith("tests"):
    current_directory = current_directory.replace("tests", "")
datasets_directory = os.path.join(current_directory, "assets/datasets/")

# Load the UTSD dataset
utsd_ds_path = os.path.join(datasets_directory, "UTSD")
utsd_ds = load_from_disk(utsd_ds_path)
utsd_df = utsd_ds.to_pandas()
print(utsd_df.head(5))

# from nordpool import elspot
# from datetime import datetime, timedelta

# prices_spot = elspot.Prices()

# # Example: Get hourly prices for Sweden (SE3) for yesterday
# data = prices_spot.hourly(
#     areas=['SE3'],
#     end_date=datetime.today(),
#     currency='EUR'
# )

# # Access the price values
# for hour in data['areas']['SE3']['values']:
#     print(f"{hour['start']} -> {hour['value']} EUR/MWh")
