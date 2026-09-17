import logging
import json

import re
from typing import Optional

logger = logging.getLogger(__name__)


def extract_json_from_response(response: str) -> Optional[dict]:
    """Extract JSON from markdown code block with error handling"""
    
    try:
        # Extract content between ```json and ```
        match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        
        if not match:
            logger.warning("Warning: No ```json code block found in response")
            return None
        
        json_str = match.group(1).strip()
        
        if not json_str:
            logger.warning("Warning: Code block is empty")
            return None
        
        data = json.loads(json_str)
        return data
    
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        logger.error(f"Failed to parse: {json_str[:100]}...")
        return None
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return None