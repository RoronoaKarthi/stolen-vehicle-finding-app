import os
import pandas as pd

# Resolve the default database file relative to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_FILE = os.path.join(PROJECT_ROOT, "data", "stolen_vehicles.csv")

def load_database(filepath=DEFAULT_DB_FILE):
    """
    Load the stolen vehicles database from the given CSV path.
    If the file or directory does not exist, it will initialize a default empty one.
    
    Args:
        filepath (str): Path to the database CSV file.
        
    Returns:
        pd.DataFrame: The loaded database.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        try:
            return pd.read_csv(filepath)
        except Exception:
            # Fall back to initializing a clean DB if CSV is corrupt
            pass
            
    df = pd.DataFrame(columns=[
        "license_plate", "make", "model", "color", 
        "owner", "contact", "reported_on"
    ])
    df.to_csv(filepath, index=False)
    return df

def save_database(df, filepath=DEFAULT_DB_FILE):
    """
    Save the database DataFrame back to CSV.
    
    Args:
        df (pd.DataFrame): The database.
        filepath (str): Path to write the CSV.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)

def register_vehicle(df, license_plate, make, model, color, owner, contact, reported_date, filepath=DEFAULT_DB_FILE):
    """
    Append a new stolen vehicle entry to the database and write it to disk.
    
    Args:
        df (pd.DataFrame): The current database.
        license_plate (str): License plate number.
        make (str): Make of the vehicle.
        model (str): Model of the vehicle.
        color (str): Color of the vehicle.
        owner (str): Owner name.
        contact (str): Owner's contact number/email.
        reported_date (str): Date reported stolen.
        filepath (str): Path to write the CSV.
        
    Returns:
        pd.DataFrame: The updated database.
    """
    new_entry = pd.DataFrame({
        "license_plate": [license_plate.strip()],
        "make": [make.strip()],
        "model": [model.strip()],
        "color": [color.strip()],
        "owner": [owner.strip()],
        "contact": [contact.strip()],
        "reported_on": [reported_date]
    })
    
    updated_df = pd.concat([df, new_entry], ignore_index=True)
    save_database(updated_df, filepath)
    return updated_df

def check_stolen_vehicle(license_plate, df):
    """
    Compare a detected license plate against database entries.
    
    Args:
        license_plate (str): The license plate string to check.
        df (pd.DataFrame): The database.
        
    Returns:
        tuple: (bool, pd.Series or None) where True means matching/stolen,
               along with the vehicle details from the database row.
    """
    if not license_plate:
        return False, None
        
    # Remove spaces and convert to uppercase for robust matching
    processed_plate = str(license_plate).replace(' ', '').upper()
    
    for idx, row in df.iterrows():
        db_plate = str(row['license_plate']).replace(' ', '').upper()
        if processed_plate == db_plate:
            return True, row
    return False, None
