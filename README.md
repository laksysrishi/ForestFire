# Forest Fire Prediction in Uttarakhand Using LSTM

## One-line Description

**Predicting forest-fire probability in Uttarakhand using an LSTM model trained on temporal weather, terrain, land-cover, and VIIRS fire data.**

## Overview

This project develops a **Long Short-Term Memory (LSTM)** deep-learning model to predict the probability of forest-fire occurrence in Uttarakhand using temporal environmental information.

The study was motivated by widespread forest fires observed across Uttarakhand between April and June 2024. The model uses environmental and terrain variables from Google Earth Engine (GEE), constructs daily feature stacks, and learns temporal patterns from the previous five available fire-event days to predict fire occurrence on a target day.

The main prediction target is **16 June 2024**, when a major fire event occurred in Uttarakhand. This date is held out from model training and used as the validation day.

## Objectives

- Develop an LSTM-based model for forest-fire probability prediction.
- Use temporal weather conditions together with terrain and land-cover information.
- Generate a spatial fire-probability map for 16 June 2024.
- Produce a binary fire/no-fire prediction map.
- Evaluate the model against VIIRS-derived fire labels.

## Study Area and Period

**Study area:** Uttarakhand, India

The analysis covers the fire season from:

```text
15 April 2024 – 30 June 2024
```

The primary validation event is:

```text
16 June 2024
```

The project report identifies 16 June 2024 as a major Uttarakhand fire event and excludes this day from the training data for validation. fileciteturn7file0L11-L24

## Input Data

The model uses six input variables:

| Variable | Source | Processing |
|---|---|---|
| Temperature | ERA5-Land hourly | Daily mean |
| Rainfall | ERA5-Land hourly | Daily total |
| Wind speed | ERA5-Land hourly | Daily mean magnitude |
| Land Use/Land Cover | ESRI | Spatial layer |
| Slope | DEM | Terrain-derived |
| Aspect | DEM | Terrain-derived |

The target variable is derived from the **NASA/NOAA-20 VIIRS** fire dataset using the confidence band. The project description states that the inputs and target are aggregated into daily composites. fileciteturn7file0L16-L20

### Weather Data

ERA5-Land hourly data are obtained in Google Earth Engine using:

```javascript
ECMWF/ERA5_LAND/HOURLY
```

The following bands are selected:

```text
temperature_2m
total_precipitation
u_component_of_wind_10m
v_component_of_wind_10m
```

Temperature is aggregated using the daily mean, rainfall using the daily sum, and wind speed is calculated from the mean U and V wind components:

```text
Wind = sqrt(U² + V²)
```

The GEE data-preparation code implements this daily aggregation. fileciteturn6file1L5-L11 fileciteturn6file1L51-L68

### Terrain

Slope and aspect are derived from the Uttarakhand DEM using the Google Earth Engine terrain products:

```javascript
ee.Terrain.products(dem)
```

The resulting variables are:

```text
Slope  → degrees
Aspect → degrees
```

The GEE implementation obtains both variables from the clipped Uttarakhand DEM. fileciteturn6file1L12-L20

### Land Use/Land Cover

The project uses ESRI land-use/land-cover data mosaicked from the relevant tiles covering Uttarakhand.

The LULC layer is clipped to the study-area boundary before being included in the daily feature stack. fileciteturn6file1L17-L20

### Fire Target

The target variable is derived from the VIIRS confidence band.

The GEE preprocessing converts the confidence layer into a binary label:

```text
1 → Fire
0 → No fire
```

using:

```javascript
confidence >= 1
```

The code then identifies days having more than one fire pixel within the study area and prepares daily feature stacks for those dates. fileciteturn6file1L21-L29 fileciteturn6file1L31-L48

## Daily Feature Stack

Each exported daily GeoTIFF contains seven bands:

```text
Band 1 → Daily mean temperature (K)
Band 2 → Daily total precipitation (m)
Band 3 → Daily mean wind speed (m/s)
Band 4 → Slope (degrees)
Band 5 → Aspect (degrees)
Band 6 → LULC class
Band 7 → Fire label
```

The GEE code explicitly defines this band order before exporting the daily feature stacks. fileciteturn6file1L74-L86

Daily feature stacks are exported using the naming convention:

```text
fire_YYYYMMDD.tif
```

with a spatial scale of approximately **1000 m** in the GEE export. fileciteturn6file1L87-L101

## Methodology

```text
ERA5-Land + DEM + ESRI LULC + VIIRS
                    │
                    ▼
          Google Earth Engine
                    │
                    ▼
          Daily Feature Stacks
                    │
                    ▼
        fire_YYYYMMDD.tif files
                    │
                    ▼
          Raster Preprocessing
                    │
                    ├── Date sorting
                    ├── Spatial alignment
                    ├── NaN removal
                    └── Feature extraction
                    │
                    ▼
          5-Day Temporal Sequences
                    │
                    ▼
        Training / Validation Split
                    │
                    ├── Training: all target days except
                    │              16 June 2024
                    │
                    └── Validation: 16 June 2024
                    │
                    ▼
          Training Sample Balancing
                    │
                    ▼
           Min-Max Normalization
                    │
                    ▼
             LSTM Network
                    │
                    ▼
          Fire Probability Output
                    │
              ┌─────┴─────┐
              ▼           ▼
       Probability Map  Binary Map
              │           │
              └─────┬─────┘
                    ▼
             VIIRS Validation
```

## Data Preparation in Google Earth Engine

The GEE workflow:

1. Loads the Uttarakhand boundary.
2. Loads ERA5-Land hourly weather data.
3. Derives slope and aspect from DEM.
4. Loads and mosaics ESRI LULC.
5. Loads VIIRS fire data.
6. Converts VIIRS confidence into a binary fire label.
7. Identifies dates containing more than one fire pixel.
8. Creates daily weather composites.
9. Combines weather, terrain, LULC and fire data.
10. Exports daily GeoTIFF feature stacks.

The code also checks for days where ERA5 data are unavailable and substitutes a fallback zero-valued image for those dates. fileciteturn6file1L104-L124

## LSTM Model

The model uses a sequence length of:

```text
5 days
```

For every pixel, the previous five exported days are used as the temporal input sequence.

The model architecture is:

```text
Input
  │
  ▼
LSTM(64, return_sequences=True)
  │
  ▼
Dropout(0.25)
  │
  ▼
LSTM(32)
  │
  ▼
Dropout(0.20)
  │
  ▼
Dense(16, ReLU)
  │
  ▼
Dense(1, Sigmoid)
  │
  ▼
Fire Probability
```

### Training configuration

| Parameter | Value |
|---|---:|
| Sequence length | 5 |
| First LSTM layer | 64 units |
| Second LSTM layer | 32 units |
| Dense layer | 16 units |
| First dropout | 0.25 |
| Second dropout | 0.20 |
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Epochs | 30 |
| Batch size | 256 |
| Early stopping patience | 5 |
| Random seed | 42 |

The notebook uses early stopping based on validation loss and restores the best model weights.

## Training Data Preparation

The raster stacks are converted into pixel-level temporal samples.

For each target date:

```text
X = previous 5 days × environmental features
y = fire label on target date
```

Samples containing NaN values in the sequence or target label are removed.

The training set excludes samples whose target date is **16 June 2024**.

The complete set of samples for 16 June 2024 is retained as the held-out validation dataset.

## Class Balancing

Because fire pixels are much less frequent than non-fire pixels, the training samples are balanced before model training.

The notebook targets a positive-fire fraction of:

```text
35%
```

Negative samples are randomly selected to achieve this approximate class balance.

The balanced training set is capped at:

```text
60,000 samples
```

to avoid excessive memory usage.

## Feature Scaling

A `MinMaxScaler` is fitted only on the balanced training data.

The same scaler is then applied to the validation data.

This scales the input variables before they are passed to the LSTM.

## Model Evaluation

The model predicts a fire probability for every validation sample.

The notebook initially converts probability to a binary prediction using:

```text
Probability > 0.5 → Fire
Probability ≤ 0.5 → No Fire
```

The validation is evaluated using:

- Confusion matrix
- Classification report
- Accuracy

The project report reports:

```text
Accuracy: 75.5%
True fire pixels detected: 60%
```

The report notes that increasing the number of training samples could further improve model performance. fileciteturn7file0L21-L24

## Prediction Maps

The trained LSTM is used to generate a spatial prediction for:

```text
16 June 2024
```

### Fire Probability Map

The predicted probabilities are reconstructed into their original raster arrangement and saved as:

```text
pred_fireprob_20240616_lstm.tif
```

Values range approximately from:

```text
0 → Low fire probability
1 → High fire probability
```

### Binary Fire Map

A binary fire map is also generated.

For the saved map, the notebook uses:

```text
Probability > 0.6 → Fire
Probability ≤ 0.6 → No Fire
```

The output is:

```text
pred_firebin_20240616_lstm.tif
```

The binary raster uses:

```text
0 → No Fire
1 → Fire
255 → NoData
```

The probability and binary maps are subsequently compared visually with the VIIRS ground-truth fire map.

## Results

The model achieved:

- **75.5% overall accuracy**
- **60% detection of true fire pixels**

The results demonstrate that temporal environmental information can be used by an LSTM to identify spatial fire probability patterns for the selected Uttarakhand event.

However, the relatively limited number of fire-event samples is an important constraint. The project report explicitly identifies increasing the number of training samples as a potential way to improve performance. fileciteturn7file0L21-L24

## Software Requirements

The Python notebook uses:

```text
Python
NumPy
Rasterio
Scikit-learn
TensorFlow / Keras
Matplotlib
```

Install the primary dependencies with:

```bash
pip install rasterio numpy scikit-learn tensorflow matplotlib
```

The data-preparation workflow is implemented in **Google Earth Engine JavaScript**.

## How to Run

### Step 1 — Prepare the GEE data

Run the GEE data-preparation script to:

- Create daily environmental composites.
- Generate VIIRS fire labels.
- Export daily feature stacks.

The exported files should follow:

```text
fire_YYYYMMDD.tif
```

and be available in the directory configured in the LSTM notebook.

### Step 2 — Configure the notebook

Update:

```python
DATA_DIR = '/content/drive/MyDrive/RS_Project'
```

if the exported data are stored elsewhere.

Important model settings are defined near the beginning of the notebook:

```python
SEQ_LEN = 5
MAX_SAMPLES = 60000
BALANCE_POS_NEG_RATIO = 0.35
RANDOM_SEED = 42
EPOCHS = 30
BATCH = 256
```

### Step 3 — Run the LSTM notebook

Run:

```text
CE703_FOREST_FIRE_ANALYSIS_LSTM.ipynb
```

The notebook will:

1. Identify and sort daily fire rasters.
2. Verify that 16 June 2024 is available.
3. Load and align the raster stacks.
4. Construct five-day temporal sequences.
5. Remove invalid samples.
6. Separate training and validation samples.
7. Balance the training classes.
8. Normalize the features.
9. Train the LSTM.
10. Evaluate the model on 16 June 2024.
11. Generate the fire-probability raster.
12. Generate the binary fire raster.

### Step 4 — Visualize the result

The final notebook cell displays:

```text
Fire Probability Map
Binary Fire Prediction Map
VIIRS Ground-Truth Fire Map
```

for 16 June 2024.

## Google Earth Engine Code

### Data Preparation

The project data-preparation script is available in Google Earth Engine:

https://code.earthengine.google.com/?scriptPath=users%2Flaksysrishi%2FIITB_Projects%3AForestFireAnalysis

### Result Visualization

The GEE result-visualization script is available at:

https://code.earthengine.google.com/?scriptPath=users%2Flaksysrishi%2FIITB_Projects%3AForestFireAnalysis_Results

## Important Notes

- The model is designed around the **fire-event days identified from VIIRS**, rather than every calendar day in the study period.
- The 16 June 2024 target day is deliberately excluded from model training.
- The GEE code exports data at approximately 1 km scale.
- Missing ERA5 days are handled using a zero-valued fallback feature image.
- The validation accuracy reported in the project documentation should not be interpreted as a general nationwide or multi-year fire-prediction accuracy; it is based on the held-out 16 June 2024 event.
- The probability-map and binary-map thresholds differ in the notebook: validation metrics use a 0.5 threshold, while the saved binary prediction map uses 0.6.

## Limitations

- The study period is short, covering only the 2024 fire season.
- The number of available fire-event samples is limited.
- The model is validated on a single major fire date.
- Fire occurrence is highly imbalanced relative to non-fire pixels.
- The current feature set does not explicitly include all possible fire drivers such as fuel moisture, vegetation condition or human activity.
- A five-day sequence captures short-term temporal dependencies but may not represent longer-term drought or fuel accumulation processes.
- The model's validation performance may not generalize directly to other years or regions.

## Future Improvements

Potential improvements include:

- Expand the training dataset to multiple years.
- Include more fire events and non-fire periods.
- Incorporate vegetation indices and fuel-moisture indicators.
- Add soil moisture and drought indices.
- Include human-accessibility and anthropogenic variables.
- Test longer temporal sequences.
- Compare LSTM with GRU, ConvLSTM and Transformer-based approaches.
- Tune the fire-probability threshold using precision-recall or ROC analysis.
- Evaluate the model using precision, recall, F1-score and ROC-AUC in addition to accuracy.
- Perform year-wise and event-wise cross-validation.
- Quantify prediction uncertainty.

## Conclusion

This project demonstrates an LSTM-based approach for spatial forest-fire probability prediction using temporal weather conditions, terrain, land cover and VIIRS fire observations. The model uses five-day environmental sequences to predict fire occurrence for the major Uttarakhand event on 16 June 2024 and produces both continuous fire-probability and binary fire maps.

The reported model achieved **75.5% accuracy and detected 60% of true fire pixels**, while the project identifies a larger training sample as the key immediate direction for improving the model. fileciteturn7file0L21-L24
