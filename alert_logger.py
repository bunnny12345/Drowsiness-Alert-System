import datetime
import logging
import json

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def log_fatigue_incident(incident_data: dict):
    """
    Handles a dictionary entry tracking historical fatigue incidents,
    calculates the elapsed time since the incident, and logs the details.

    Expected incident_data format:
    {
        "incident_id": str,
        "user_id": str,
        "timestamp": str (ISO format),
        "severity": str
    }
    """
    try:
        # Validate data presence
        required_keys = ["incident_id", "user_id", "timestamp", "severity"]
        if not all(key in incident_data for key in required_keys):
            raise ValueError(f"Missing required fields in incident data: {incident_data}")

        # Calculate time elapsed
        incident_time = datetime.datetime.fromisoformat(incident_data["timestamp"])
        now = datetime.datetime.now()
        elapsed = now - incident_time

        # Prepare log message
        log_message = (
            f"Fatigue Incident Recorded | ID: {incident_data['incident_id']} | "
            f"User: {incident_data['user_id']} | Severity: {incident_data['severity']} | "
            f"Occurred: {elapsed.total_seconds() / 60:.2f} minutes ago"
        )

        # Log the incident
        logger.info(log_message)
        return True

    except Exception as e:
        logger.error(f"Failed to log fatigue incident: {e}")
        return False

if __name__ == "__main__":
    # Example usage
    sample_incident = {
        "incident_id": "FAT-001",
        "user_id": "USR-99",
        "timestamp": datetime.datetime.now().isoformat(),
        "severity": "High"
    }
    log_fatigue_incident(sample_incident)
