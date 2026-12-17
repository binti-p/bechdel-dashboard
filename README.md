# Bechdel Test Dashboard

An interactive dashboard exploring how films perform on the Bechdel Test across different time periods, genres, and production budgets.

**Live Dashboard: [https://bechdel-dashboard.onrender.com](https://bechdel-dashboard.onrender.com)**

## Interactive Features

- Drag across years in either of the first two charts to filter all three views.
- Double-click to clear a year selection.
- Click a genre in the third chart to filter the first two views.
- Hover over chart elements to see additional details.

## Getting Started

### Prerequisites

- Python 3.9 or later
- pip

### 1. Clone the repository

```bash
git clone https://github.com/binti-p/bechdel-dashboard.git
cd bechdel-dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

```bash
python app.py
```

Open **http://127.0.0.1:8050** in your browser.

## Data

The dashboard uses data from two sources:

- **[FiveThirtyEight Bechdel Test Dataset](https://github.com/fivethirtyeight/data/tree/master/bechdel)** 
- **[The Movie Database (TMDB)](https://www.themoviedb.org/)** 

### Regenerating the dataset (Optional)

The processed dataset is already in the csv, so this step is only necessary if you want to rebuild it.

The `clean_data.py` script retrieves movie genre information from TMDB and generates `bechdel_clean.csv`.


Set your TMDB API key as an environment variable:

**macOS / Linux**
```bash
export TMDB_API_KEY="your_api_key"
```

**Windows**
```bash
setx TMDB_API_KEY "your_api_key"
```

Then run:

```bash
python clean_data.py
```

This generates the processed CSV used by the dashboard.

## Tech Stack

- Python
- Dash
- Plotly
- Pandas
- NumPy