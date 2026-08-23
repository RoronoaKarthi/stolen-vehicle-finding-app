import geocoder
import logging

logger = logging.getLogger(__name__)

def get_current_location():
    """
    Retrieves the current coordinates (latitude, longitude) and city name
    based on the machine's external IP address.
    
    Returns:
        tuple: (latlng, city) where:
            - latlng is a list [latitude, longitude] or None if unavailable.
            - city is a string with the city name or "Unknown City".
    """
    try:
        g = geocoder.ip('me')
        if g.ok:
            return g.latlng, g.city
        else:
            logger.warning(f"Geocoder was unable to retrieve details: {g.status}")
            return None, "Unknown City"
    except Exception as e:
        logger.error(f"Error fetching current location: {str(e)}")
        return None, "Unknown City"
