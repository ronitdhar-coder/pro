"""Multilingual advisory placeholder."""


SUPPORTED_LANGUAGES = ("English", "Hindi", "Marathi")


def get_advisory(_action: str, language: str) -> str:
    """Return reviewed advisory text in the selected language."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Unsupported language")
    raise NotImplementedError("Advisory generation is not implemented yet.")
SUPPORTED_LANGUAGES = ("English", "Hindi", "Marathi")


ADVISORIES = {
    "INVALID_IMAGE": {
        "English": "Upload a valid, clear crop image.",
        "Hindi": "एक वैध और स्पष्ट फसल की तस्वीर अपलोड करें।",
        "Marathi": "वैध आणि स्पष्ट पिकाचा फोटो अपलोड करा.",
    },
    "CLARIFY_IMAGE": {
        "English": "Upload a clearer photo and verify the crop and affected leaf.",
        "Hindi": "एक स्पष्ट तस्वीर अपलोड करें और फसल तथा प्रभावित पत्ती की पुष्टि करें।",
        "Marathi": "अधिक स्पष्ट फोटो अपलोड करा आणि पीक व प्रभावित पान तपासा.",
    },
    "URGENT_INSPECTION": {
        "English": "Inspect the crop immediately and seek local agricultural guidance.",
        "Hindi": "तुरंत फसल का निरीक्षण करें और स्थानीय कृषि मार्गदर्शन लें।",
        "Marathi": "तुरंत पिकाचे निरीक्षण करा आणि स्थानिक कृषी मार्गदर्शन घ्या.",
    },
    "MONITOR": {
        "English": "Monitor the crop closely and prepare preventive disease management.",
        "Hindi": "फसल की नियमित निगरानी करें और रोग-निवारक प्रबंधन तैयार करें।",
        "Marathi": "पिकाचे काळजीपूर्वक निरीक्षण करा आणि प्रतिबंधात्मक व्यवस्थापन तयार करा.",
    },
    "ROUTINE_MONITORING": {
        "English": "Continue routine monitoring and follow standard crop-care practices.",
        "Hindi": "नियमित निगरानी जारी रखें और मानक फसल देखभाल अपनाएं।",
        "Marathi": "नियमित निरीक्षण सुरू ठेवा आणि मानक पिक देखभाल पद्धती अनुसरा.",
    },
}


def get_advisory(action: str, language: str) -> str:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Unsupported language")
    if action not in ADVISORIES:
        raise ValueError("Unknown action code")
    return ADVISORIES[action][language]
