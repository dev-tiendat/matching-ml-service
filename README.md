# Synco ML Service

Machine learning microservice for KNN-based matchmaking in Synco dating app.

## Features

- **KNN Matching**: K-Nearest Neighbors algorithm for profile similarity
- **4 Feature Groups**: Location, Age, Interests, Lifestyle
- **Location-Based Filtering**: Haversine distance with configurable radius
- **Direct Filters**: Gender, orientation, language compatibility
- **Bray-Curtis Scoring**: Match compatibility percentages
- **PostgreSQL Integration**: Async profile loading with asyncpg

## Architecture

Adapted from [AI-Matchmaker](https://github.com/benhowell/matchmaker) with major simplifications:
- Removed 12 OkCupid-specific features
- Added location proximity matching
- Replaced CSV loading with PostgreSQL
- Configurable feature weights

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Set environment variables:

```bash
export DATABASE_URL="postgresql://user:pass@localhost:5432/synco_db"
export MAX_DISTANCE_KM=50
export MAX_AGE_DIFFERENCE=20
```

## Usage

```python
from app.matching.model import find_best_match

# Find best match for user
result = find_best_match(
    user_id=123,
    candidate_ids=[456, 789, 101],
    max_distance_km=50,
    return_top_n=3
)

print(result['matches'][0]['match_score'])  # 87% compatibility
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test file
pytest tests/test_location.py
```

## Feature Weights

Default configuration (from `app/matching/config.py`):

- **Location**: 40% - Geographic proximity
- **Interests**: 25% - Shared hobbies/activities
- **Age**: 20% - Age compatibility
- **Lifestyle**: 15% - Smoking, drinking, pets

## Algorithm Overview

1. **Load Profiles**: Query PostgreSQL for user + candidates
2. **Direct Filters**: Gender, orientation, language (hard requirements)
3. **Location Filter**: Haversine distance within radius
4. **Feature Encoding**: Normalize and scale 4 feature groups
5. **KNN Search**: Find K nearest neighbors (Euclidean distance)
6. **Scoring**: Bray-Curtis distance for match percentages
7. **Return**: Top N matches with compatibility breakdown

## Project Structure

```
python-ml-service/
├── app/
│   ├── matching/
│   │   ├── config.py          # Feature weights & thresholds
│   │   ├── model.py           # Core KNN matching logic
│   │   ├── preprocessing.py   # Feature encoding (4 groups)
│   │   ├── scoring.py         # Bray-Curtis match scoring
│   │   ├── location.py        # Haversine distance & filtering
│   │   └── filters.py         # Direct lookup filters
│   └── db/
│       └── loader.py          # PostgreSQL profile queries
└── tests/
    ├── test_config.py
    ├── test_location.py
    ├── test_filters.py
    ├── test_preprocessing.py
    └── test_scoring.py
```

## Key Differences from matchmaker

| Feature | matchmaker | Synco ML Service |
|---------|-----------|-----------------|
| Data Source | CSV (60K OkCupid profiles) | PostgreSQL (Synco users) |
| Features | 16 (body_type, diet, education, etc.) | 4 (location, age, interests, lifestyle) |
| Location | Not supported | Haversine distance + radius filter |
| Weights | Hardcoded scaling ranges | Configurable via config.py |
| Language | Python 2 compatible | Python 3.8+ with type hints |

## Performance

- Match latency: <500ms for 50 candidates (target)
- Minimum test coverage: >80%
- Database queries: Async with asyncpg for concurrency

## License

MIT (matching original matchmaker license)
