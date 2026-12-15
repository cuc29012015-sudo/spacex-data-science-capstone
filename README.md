# Falcon 9 Landing Outcomes

Reproducible work for the IBM Applied Data Science Capstone. The report uses historical course snapshots, which cover different observation periods and must be interpreted separately.

## Run locally

Install the dependencies listed in `requirements.txt`. Run `python analysis.py` from this folder to generate the analysis and Folium HTML files in `outputs`. Run `python dashboard.py` and open the localhost address printed in the terminal. The notebooks reproduce the individual stages. Folium requires internet access for its map tiles and browser libraries.

## Data

- [IBM archived SpaceX API response](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/API_call_spacex_api.json)
- [IBM Falcon 9 launch dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_1.csv)
- [IBM labeled launch dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv)
- [IBM SQL dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/labs/module_2/data/Spacex.csv)
- [IBM mapping dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_geo.csv)
- [Historical Wikipedia revision used by the course](https://en.wikipedia.org/w/index.php?title=List_of_Falcon_9_and_Falcon_Heavy_launches&oldid=1027686922), accessed as a local snapshot for reproducibility. The source page contains its Creative Commons attribution details.

The live SpaceX API returned an error during this run. API collection uses the archived response. Optional entity joins run if the public catalogs are available locally. No successful-landing labels are inferred from mission-success values.

The label groups failed and unattempted landings together. Evaluation uses an 80/20 chronological split and selects hyperparameters using training-only cross-validation. This is an educational analysis of a small historical sample.
