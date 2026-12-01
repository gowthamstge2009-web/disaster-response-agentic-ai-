"""Multilingual UI translation dictionary (English, Tamil, Hindi)."""

from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Disaster Assessment & Response Command Report",
        "subtitle": "Advisory Flood Situational Awareness (Human Approval Required)",
        "skip_to_content": "Skip to main content",
        "language_label": "Language",
        "theme_toggle": "Toggle Dark/Light Mode",
        "summary_heading": "Executive Flood Summary",
        "flooded_area": "Flooded Area (sq km)",
        "buildings_affected": "Buildings Affected",
        "people_at_risk": "Estimated People at Risk",
        "blocked_roads": "Blocked Road Segments",
        "priority_heading": "Priority Intervention Zones",
        "allocations_heading": "Advisory Resource Deployment & Routes",
        "detections_heading": "Georeferenced Detections (Accessible Table)",
        "video_heading": "UAV Annotated Video & Event Transcript",
        "advisory_banner": (
            "ADVISORY ONLY: All priority rankings and resource allocations require "
            "verification and explicit approval by an authorized incident commander."
        ),
        "approve_label": "Commander Approval (Advisory Sign-off)",
        "map_heading": "Interactive Mission Map",
        "legend_heading": "Filterable Layer Legend",
        "sr_summary_heading": "Screen Reader Spatial Summary",
    },
    "ta": {
        "title": "பேரிடர் மதிப்பீடு மற்றும் மீட்பு அறிக்கை",
        "subtitle": "வெள்ள நிலைமை ஆலோசனை (மனித ஒப்புதல் அவசியம்)",
        "skip_to_content": "முதன்மை உள்ளடக்கத்திற்கு செல்லவும்",
        "language_label": "மொழி",
        "theme_toggle": "இருள் / ஒளி பயன்முறை",
        "summary_heading": "வெள்ள பாதிப்பு சுருக்கம்",
        "flooded_area": "வெள்ளம் சூழ்ந்த பரப்பு (ச.கி.மீ)",
        "buildings_affected": "பாதிக்கப்பட்ட கட்டிடங்கள்",
        "people_at_risk": "அபாயத்தில் உள்ள மக்கள் (மதிப்பீடு)",
        "blocked_roads": "தடுக்கப்பட்ட சாலைகள்",
        "priority_heading": "முன்னுரிமை மீட்பு மண்டலங்கள்",
        "allocations_heading": "வள ஒதுக்கீடு மற்றும் மாற்று வழிகள்",
        "detections_heading": "புவி-குறியிடப்பட்ட கண்டறிதல்கள் (அட்டவணை)",
        "video_heading": "UAV வீடியோ மற்றும் நிகழ்வு சுருக்கம்",
        "advisory_banner": (
            "ஆலோசனை மட்டும்: அனைத்து முன்னுரிமைகளும் வள ஒதுக்கீடுகளும் "
            "அதிகாரப்பூர்வ தளபதியின் ஒப்புதலுக்குப் பிறகே செயல்படுத்தப்பட வேண்டும்."
        ),
        "approve_label": "தளபதி ஒப்புதல் (ஆலோசனை சரிபார்ப்பு)",
        "map_heading": "ஊடாடும் பேரிடர் வரைபடம்",
        "legend_heading": "அடுக்கு விளக்கம் மற்றும் வடிகட்டி",
        "sr_summary_heading": "திரை வாசிப்பான் சுருக்கம்",
    },
    "hi": {
        "title": "आपदा आकलन एवं प्रतिक्रिया कमान रिपोर्ट",
        "subtitle": "बाढ़ स्थिति सलाहकार प्रणाली (मानवीय स्वीकृति आवश्यक)",
        "skip_to_content": "मुख्य सामग्री पर जाएं",
        "language_label": "भाषा",
        "theme_toggle": "डार्क / लाइट मोड बदलें",
        "summary_heading": "बाढ़ प्रभाव सारांश",
        "flooded_area": "बाढ़ प्रभावित क्षेत्र (वर्ग किमी)",
        "buildings_affected": "प्रभावित इमारतें",
        "people_at_risk": "जोखिम में अनुमानित जनसंख्या",
        "blocked_roads": "अवरुद्ध सड़क खंड",
        "priority_heading": "प्राथमिकता राहत क्षेत्र",
        "allocations_heading": "सलाहकार संसाधन तैनाती एवं मार्ग",
        "detections_heading": "भू-संदर्भित पहचान तालिका",
        "video_heading": "यूएवी एनोटेटेड वीडियो एवं विवरण",
        "advisory_banner": (
            "केवल सलाहकार: सभी प्राथमिकताएं और संसाधन आवंटन अधिकृत कमांडर की "
            "समीक्षा और स्पष्ट स्वीकृति के अधीन हैं।"
        ),
        "approve_label": "कमांडर स्वीकृति (सलाहकार हस्ताक्षर)",
        "map_heading": "इंटरैक्टिव मिशन मानचित्र",
        "legend_heading": "लेयर फ़िल्टर और संकेत",
        "sr_summary_heading": "स्क्रीन रीडर स्थानिक सारांश",
    },
}


def get_translations(lang: str = "en") -> dict[str, str]:
    """Return UI label strings for the requested language, defaulting to English."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"])
