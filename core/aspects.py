"""
Unified Aspects Definition Module
Integrating FEMA-7, HumAID-11, OHCA-2022, UN-9, Zguir-2025 and other standardized schemas
"""

import re
from typing import Dict, List, Any
from core.aspect_taxonomy import detect_crisis_subtype, SUBTYPE_ACTION_FAMILY

# Respiratory (airborne or droplet) outbreaks, matched as whole words in the
# type, name and description. Only these get the respirator, pulse oximeter
# and ventilation items of the outbreak example list. Bare "flu" is left out:
# dengue reports often say "flu-like symptoms".
_RESPIRATORY_OUTBREAK = re.compile(
    r"\b(?:covid(?:-19)?|coronavirus|sars|mers|middle east respiratory syndrome|influenza|"
    r"(?:avian|bird|swine|spanish) flu|h1n1|h5n1|h7n9|delta variant|omicron|pneumonia|pneumonic|"
    r"respiratory|tuberculosis|measles)\b"
)


def _is_respiratory_outbreak(crisis_info: Dict[str, Any]) -> bool:
    text = " ".join(str(crisis_info.get(k) or "") for k in ("type", "name", "description")).lower()
    return bool(_RESPIRATORY_OUTBREAK.search(text))


class AspectsDefinition:
    """Unified Aspects Definition"""

    # FEMA-7 Emergency Management Dimensions
    FEMA_7 = {
        "safety_security": {
            "name": "Safety and Security",
            "name_en": "Safety and Security",
            "description": "Personnel safety, property safety, community safety",
            "sub_aspects": [
                "Personnel Safety", "Property Safety", "Community Safety", "Search and Rescue", "Evacuation", "Shelter in Place",
                "Emergency Alert", "Safety Inspection", "Risk Assessment"
            ]
        },
        "food_water_shelter": {
            "name": "Food and Water and Shelter",
            "name_en": "Food and Water and Shelter",
            "description": "Food supply, drinking water, temporary shelter",
            "sub_aspects": [
                "Food Supply", "Drinking Water", "Temporary Shelter", "Tents", "Blankets", "Food Distribution",
                "Water Safety", "Food Storage", "Kitchen Equipment"
            ]
        },
        "health_medical": {
            "name": "Health and Medical",
            "name_en": "Health and Medical",
            "description": "Medical treatment, public health, psychological counseling",
            "sub_aspects": [
                "First Aid", "Medical Treatment", "Medication Supply", "Vaccination", "Testing",
                "Isolation Treatment", "Psychological Support", "Disease Prevention", "Medical Equipment", "Hospital"
            ]
        },
        "energy": {
            "name": "Energy",
            "name_en": "Energy",
            "description": "Power supply, fuel, heating",
            "sub_aspects": [
                "Power Supply", "Power Generation Equipment", "Fuel", "Gas", "Heating", "Backup Power",
                "Solar Energy", "Generator"
            ]
        },
        "communications": {
            "name": "Communications",
            "name_en": "Communications",
            "description": "Communication infrastructure, information dissemination",
            "sub_aspects": [
                "Communication Infrastructure", "Mobile Communication", "Satellite Phone", "Radio", "Broadcast",
                "Information Release", "Network", "Walkie-Talkie"
            ]
        },
        "transportation": {
            "name": "Transportation",
            "name_en": "Transportation",
            "description": "Roads, transportation vehicles, transport corridors",
            "sub_aspects": [
                "Roads", "Bridges", "Railways", "Aviation", "Ships", "Public Transport",
                "Cargo Transport", "Evacuation Vehicles", "Ambulance"
            ]
        },
        "hazardous_materials": {
            "name": "Hazardous Materials",
            "name_en": "Hazardous Materials",
            "description": "Dangerous chemicals, pollution handling",
            "sub_aspects": [
                "Chemicals", "Radioactive Material", "Biological Hazards", "Pollution Treatment", "Waste",
                "Hazardous Material Leak", "Personal Protective Equipment"
            ]
        }
    }

    # OHCA-2022 / UN-9 Humanitarian Response Dimensions
    HUMANITARIAN = {
        "education": {
            "name": "Education",
            "name_en": "Education",
            "description": "Schools, educational resources, child education",
            "sub_aspects": [
                "Schools", "Educational Resources", "Child Education", "Online Learning", "Teacher Training",
                "School Reconstruction", "Educational Equipment"
            ]
        },
        "protection": {
            "name": "Protection",
            "name_en": "Protection",
            "description": "Personal protection, child protection, vulnerable populations",
            "sub_aspects": [
                "Personal Safety", "Child Protection", "Women Protection", "Elderly Protection", "Disability Support",
                "Domestic Violence Prevention", "Human Trafficking Prevention", "Human Rights Protection"
            ]
        },
        "food_security": {
            "name": "Food Security and Livelihoods",
            "name_en": "Food Security and Livelihoods",
            "description": "Food supply, livelihood recovery, agricultural production",
            "sub_aspects": [
                "Food Supply", "Agriculture", "Livestock", "Fisheries", "Income Recovery", "Employment",
                "Cash Assistance", "Food Distribution", "Nutrition"
            ]
        },
        "shelter_nfi": {
            "name": "Shelter and Non-Food Items",
            "name_en": "Shelter and Non-Food Items",
            "description": "Housing, temporary shelter, living supplies",
            "sub_aspects": [
                "Permanent Housing", "Temporary Housing", "Tents", "Mosquito Nets", "Cookware", "Dinnerware",
                "Clothing", "Blankets", "Mattresses"
            ]
        },
        "health": {
            "name": "Health",
            "name_en": "Health",
            "description": "Medical services, disease control, public health",
            "sub_aspects": [
                "Medical Services", "Disease Control", "Vaccines", "Medications", "Hospital", "Clinic",
                "Mental Health", "Chronic Disease", "Maternal Care"
            ]
        },
        "water": {
            "name": "Water",
            "name_en": "Water",
            "description": "Water supply, safe drinking water",
            "sub_aspects": [
                "Water Supply", "Drinking Water", "Wells", "Water Pumps", "Water Treatment", "Water Storage",
                "Bottled Water", "Water Truck"
            ]
        },
        "wash": {
            "name": "Sanitation and Hygiene",
            "name_en": "Sanitation and Hygiene",
            "description": "Sanitation facilities, personal hygiene, wastewater treatment",
            "sub_aspects": [
                "Toilets", "Showers", "Wastewater Treatment", "Waste Management", "Disinfection",
                "Hand Washing Facilities", "Hygiene Products", "Soap"
            ]
        },
        "cash_assistance": {
            "name": "Cash Assistance",
            "name_en": "Cash Assistance",
            "description": "Financial assistance, financial services",
            "sub_aspects": [
                "Cash", "Banking", "Transfer", "Vouchers", "Insurance", "Loans"
            ]
        },
        "infrastructure": {
            "name": "Infrastructure",
            "name_en": "Infrastructure",
            "description": "Roads, bridges, power, communications",
            "sub_aspects": [
                "Roads", "Bridges", "Power", "Communications", "Drainage", "Schools", "Hospital"
            ]
        }
    }

    # Zguir-2025 Detailed Supplies Classification
    SUPPLIES = {
        "medical_supplies": {
            "name": "Medical Supplies",
            "name_en": "Medical Supplies",
            "sub_categories": [
                "First Aid Supplies", "Medical Tools", "Medications", "Diagnostic Equipment", "Respiratory Support Equipment",
                "Mobility Assistance Equipment", "Laboratory Equipment", "Cold Chain Equipment"
            ]
        },
        "wash_supplies": {
            "name": "Water, Sanitation, and Hygiene",
            "name_en": "Water, Sanitation, and Hygiene",
            "sub_categories": [
                "Water Storage Equipment", "Water Pumps", "Water Treatment", "Sanitation Facilities", "Personal Hygiene",
                "Cleaning Supplies", "Toilets", "Showers"
            ]
        },
        "shelter_supplies": {
            "name": "Shelter and Housing",
            "name_en": "Shelter and Housing",
            "sub_categories": [
                "Tents", "Tarps", "Beds", "Mattresses", "Mosquito Nets", "Privacy Screens",
                "Shelter Repair"
            ]
        },
        "food_nutrition": {
            "name": "Food and Nutrition",
            "name_en": "Food and Nutrition",
            "sub_categories": [
                "Staple Food", "Protein", "Cooking Supplies", "High Energy Food", "Ready-to-Eat Food",
                "Beverages", "Baby Food", "Nutrition Supplements"
            ]
        },
        "clothing_warmth": {
            "name": "Clothing and Warmth",
            "name_en": "Clothing and Warmth",
            "sub_categories": [
                "Undergarments", "Footwear", "Hats", "Gloves", "Waterproof Clothing", "Scarves",
                "Socks", "Jackets", "Thermal Items", "Blankets", "Sleeping Bags"
            ]
        },
        "communication_power": {
            "name": "Communication and Power",
            "name_en": "Communication and Power",
            "sub_categories": [
                "GPS", "Satellite Phone", "Radio", "Loudspeaker", "Broadband", "Weather Radio",
                "Solar Kit", "Generator", "Batteries", "Charger", "Fuel", "Lighting"
            ]
        },
        "transport_supplies": {
            "name": "Transportation",
            "name_en": "Transportation",
            "sub_categories": [
                "Vehicle Parts", "Vehicles", "Ground Transport", "Water Transport", "Air Transport",
                "Spare Parts", "Tire Chains"
            ]
        },
        "education_recreation": {
            "name": "Education and Recreation",
            "name_en": "Education and Recreation",
            "sub_categories": [
                "Educational Supplies", "Stationery", "Games", "Toys", "Sports Equipment", "Books",
                "Art Supplies", "Musical Instruments"
            ]
        },
        "equipment_tools": {
            "name": "Equipment and Tools",
            "name_en": "Equipment and Tools",
            "sub_categories": [
                "IT Equipment", "Office Supplies", "Emergency Tools", "Basic Tools", "Material Handling Equipment",
                "Kitchen Supplies", "Fire Equipment"
            ]
        },
        "money_finance": {
            "name": "Money and Finance",
            "name_en": "Money and Finance",
            "sub_categories": [
                "Cash", "Credit Card", "Gift Card", "Online Transfer", "Donation Link"
            ]
        },
        "infant_care": {
            "name": "Infant Care",
            "name_en": "Infant Care",
            "sub_categories": [
                "Baby Food", "Diapers", "Baby Carrier", "Crib", "Pacifier"
            ]
        }
    }

    # Crisis-Specific Aspects (Dynamically adjusted based on crisis type)
    CRISIS_SPECIFIC = {
        "Natural Disaster": {
            "earthquake": {
                "name": "Earthquake",
                "priority_aspects": ["safety_security", "health_medical", "shelter_nfi", "infrastructure"],
                "specific_needs": [
                    "Search and Rescue Equipment", "Life Detection Equipment", "Demolition Tools", "Temporary Shelter", "Blankets",
                    "Medical Team", "First Aid Supplies", "Psychological Support", "Food", "Drinking Water"
                ]
            },
            "flood": {
                "name": "Flood",
                "priority_aspects": ["safety_security", "food_water_shelter", "wash", "health_medical"],
                "specific_needs": [
                    "Life Raft", "Life Jacket", "Sandbags", "Pumping Equipment", "Temporary Shelter",
                    "Food", "Drinking Water", "Disinfectant", "Medical Team", "Disease Prevention"
                ]
            },
            "typhoon": {
                "name": "Typhoon/Hurricane",
                "priority_aspects": ["safety_security", "shelter_nfi", "health_medical", "infrastructure"],
                "specific_needs": [
                    "Reinforcement Material", "Waterproof Tape", "Generator", "Food", "Drinking Water",
                    "Medical Supplies", "Reconstruction Material", "Psychological Support"
                ]
            },
            "wildfire": {
                "name": "Wildfire",
                "priority_aspects": ["safety_security", "health_medical", "shelter_nfi", "hazardous_materials"],
                "specific_needs": [
                    "Fire Suppression Equipment", "Protective Clothing", "Respirator", "Temporary Shelter", "Air Purification",
                    "Medical Team", "Evacuation", "Animal Management"
                ]
            }
        },
        "Infectious Disease": {
            "viral": {
                "name": "Viral",
                "priority_aspects": ["health_medical", "wash", "protection", "communications"],
                "specific_needs": [
                    "Mask", "Protective Suit", "Gloves", "Disinfectant", "Testing Kit",
                    "Vaccine", "Antiviral Drug", "Ventilator", "Isolation Facility", "Thermometer"
                ]
            },
            "bacterial": {
                "name": "Bacterial",
                "priority_aspects": ["health_medical", "wash", "water", "communications"],
                "specific_needs": [
                    "Antibiotic", "Disinfectant", "Cleaning Supplies", "Drinking Water", "Sanitation Facility",
                    "Medical Supplies", "Vaccine", "Hygiene Education"
                ]
            }
        },
        "Epidemic": {
            "respiratory": {
                "name": "Respiratory Disease",
                "priority_aspects": ["health_medical", "wash", "communications", "protection"],
                "specific_needs": [
                    "Mask", "N95 Mask", "Protective Suit", "Ventilator", "Oxygen",
                    "Vaccine", "Testing Kit", "Isolation Ward", "Ventilation Equipment", "Disinfectant"
                ]
            },
            "waterborne": {
                "name": "Waterborne Disease",
                "priority_aspects": ["water", "wash", "health_medical", "food_security"],
                "specific_needs": [
                    "Drinking Water", "Water Purification Equipment", "Oral Rehydration Salts", "Disinfectant", "Toilet",
                    "Wastewater Treatment", "Food", "Hygiene Education"
                ]
            },
            "vectorborne": {
                "name": "Vector-Borne Disease",
                "priority_aspects": ["health_medical", "wash", "protection", "communications"],
                "specific_needs": [
                    "Insect Repellent", "Mosquito Net", "Insecticide", "Protective Suit", "Vaccine",
                    "Testing Equipment", "Vector Control", "Hygiene Education"
                ]
            }
        }
    }
    
    @classmethod
    def get_all_aspects(cls) -> Dict[str, Any]:
        """Get all Aspects definitions"""
        return {
            "fema_7": cls.FEMA_7,
            "humanitarian": cls.HUMANITARIAN,
            "supplies": cls.SUPPLIES
        }

    @classmethod
    def get_aspects_by_crisis_type(cls, crisis_type: str, crisis_subtype: str = None) -> Dict[str, Any]:
        """
        Get relevant Aspects based on crisis type

        Args:
            crisis_type: Crisis type (Natural Disaster/Infectious Disease/Epidemic)
            crisis_subtype: Crisis subtype (e.g., earthquake, flood)

        Returns:
            Related Aspects definition
        """
        if crisis_type in cls.CRISIS_SPECIFIC:
            if crisis_subtype and crisis_subtype in cls.CRISIS_SPECIFIC[crisis_type]:
                return cls.CRISIS_SPECIFIC[crisis_type][crisis_subtype]
            else:
                return list(cls.CRISIS_SPECIFIC[crisis_type].values())[0] if cls.CRISIS_SPECIFIC[crisis_type] else {}

        return {
            "priority_aspects": list(cls.FEMA_7.keys()),
            "specific_needs": []
        }

    @classmethod
    def get_aspect_suggestions(cls, crisis_info: Dict[str, Any]) -> List[str]:
        """
        Get Aspects suggestions based on crisis information

        Args:
            crisis_info: Crisis information dictionary

        Returns:
            List of suggested Aspects
        """
        crisis_type = crisis_info.get('type', '')
        severity = crisis_info.get('severity', 3)
        location = crisis_info.get('location', '')

        suggestions = []

        for category, aspects in cls.FEMA_7.items():
            suggestions.append({
                "id": category,
                "name": aspects["name"],
                "name_en": aspects["name_en"],
                "sub_aspects": aspects["sub_aspects"]
            })

        for category, aspects in cls.HUMANITARIAN.items():
            suggestions.append({
                "id": category,
                "name": aspects["name"],
                "name_en": aspects["name_en"],
                "sub_aspects": aspects["sub_aspects"]
            })

        return suggestions

    @classmethod
    def get_supplies_suggestions(cls, crisis_info: Dict[str, Any]) -> Dict[str, List[str]]:
        """
        Example supply list for the kind of hazard (generic, not derived from
        the aspects of this crisis; the interface labels it so).

        The hazard is the detected subtype (core.aspect_taxonomy), so the list
        no longer depends on the crisis name containing a hazard word; outbreaks
        are also recognised from the type. Hazards without a list of their own
        get the generic one.

        Args:
            crisis_info: Crisis information dictionary

        Returns:
            Supplies suggestion dictionary
        """
        crisis_type = str(crisis_info.get('type') or '').lower()
        subtype = detect_crisis_subtype(crisis_info)

        supplies = {}

        # The lists are generic examples by hazard. DRAFT wording, not yet
        # reviewed by a practitioner.
        # Generic ready-to-eat food list (no hot water/cooking needed, directly consumable at rescue site)
        _ready_to_eat = ["Bread", "Compressed Biscuit", "Energy Bar", "Canned Food", "Ready-to-Eat Rice",
                         "Chocolate", "Culturally appropriate ready-to-eat food", "Nuts", "Bottled Water",
                         "Electrolyte Drink"]
        # Infant feeding as in the Operational Guidance on Infant and Young Child
        # Feeding in Emergencies (IFE Core Group, v3.0, 2017), the source named by
        # the domain review: support breastfeeding, and give infant formula only
        # through targeted programmes after assessment, not in general distributions.
        _baby_elderly = ["Breastfeeding support; infant formula only through targeted, assessed programmes",
                         "Baby Food", "Liquid Nutrition", "Soft Bread"]

        if subtype == 'earthquake':
            supplies["Medical"] = ["First Aid Kit", "Stretcher", "Splint", "Tourniquet", "Disinfectant", "Mask", "Protective Suit"]
            supplies["Shelter"] = ["Tent", "Blanket", "Sleeping Bag", "Tarp"]
            supplies["Food (Ready-to-Eat)"] = _ready_to_eat
            supplies["Special Population Food"] = _baby_elderly
            supplies["Tools"] = ["Flashlight", "Battery", "Radio", "Prying Tool", "Life Detection Equipment"]
        elif subtype in ('flood', 'dam_failure'):  # a dam failure is a flood hazard
            supplies["Rescue"] = ["Life Raft", "Life Jacket", "Life Ring", "Sandbag", "Water Pump"]
            supplies["Medical"] = ["First Aid Kit", "Waterproof Medical Kit", "Disinfectant", "Oral Rehydration Salts"]
            supplies["Shelter"] = ["Tent", "Tarp", "Blanket", "Mattress"]
            supplies["Food (Ready-to-Eat)"] = _ready_to_eat
            supplies["Water Purification"] = ["Water Purification Tablet", "Filter", "Bottled Water", "Water Bucket"]
        elif (SUBTYPE_ACTION_FAMILY.get(subtype) == 'outbreak'
              or 'infectious disease' in crisis_type or 'epidemic' in crisis_type):
            # DRAFT: written to fit every outbreak, not only respiratory ones.
            # No antivirals (none for dengue; cholera is bacterial and is
            # treated with oral rehydration and IV fluids). No aspirin or
            # ibuprofen while dengue is possible (bleeding risk, WHO dengue
            # guidance). Respirators, pulse oximeters and ventilated isolation
            # only for respiratory outbreaks.
            respiratory = _is_respiratory_outbreak(crisis_info)
            supplies["Protection"] = ["Mask", "Gloves", "Protective Suit", "Goggles", "Face Shield"]
            supplies["Medical"] = ["Thermometer", "Oral Rehydration Salts",
                                   "Paracetamol (no aspirin or ibuprofen while dengue is possible)",
                                   "Vaccine (where one exists for the disease)", "Testing Kit"]
            supplies["Disinfection"] = ["Disinfectant", "Alcohol", "Hand Soap", "Disinfectant Wipe",
                                        "Water treatment (chlorine)"]
            supplies["Isolation"] = ["Isolation Ward", "Protective Barrier"]
            if respiratory:
                supplies["Protection"].insert(1, "N95 Mask")
                supplies["Medical"].append("Pulse Oximeter")
                supplies["Isolation"].append("Independent Ventilation System")
            # No milk: distributions of milk products run against the infant-feeding guidance cited above.
            supplies["Home Storage Food"] = ["Bread", "Canned Food", "Ready-to-Eat Rice", "Vitamin Tablet", "Bottled Water"]
        elif subtype == 'typhoon':
            supplies["Shelter"] = ["Reinforcement Material", "Waterproof Tape", "Wooden Board", "Tarp"]
            # DRAFT. No candles: a fire risk in damaged and crowded housing.
            # Generators only outdoors: carbon monoxide poisoning is a known
            # cause of deaths after hurricanes.
            supplies["Power"] = ["Generator (outdoors only: carbon monoxide risk)", "Battery or solar lights",
                                 "Spare batteries", "Power Bank"]
            supplies["Food (Ready-to-Eat)"] = _ready_to_eat
            supplies["Medical"] = ["First Aid Kit", "Common Medication", "Wound Dressing"]
        elif subtype == 'wildfire':
            # DRAFT. Wildland firefighting gear, not household extinguishers or fire blankets.
            supplies["Fire Suppression"] = ["Wildland firefighting PPE", "Firefighting Suit", "Respirator"]
            supplies["Medical"] = ["Burn Cream", "First Aid Kit", "Bandage", "Saline"]
            # N95/P2 respirators filter smoke particles; a gas mask is not the device for wildfire smoke.
            supplies["Protection"] = ["Protective Suit", "N95/P2 respirators", "Protective Gloves"]
            supplies["Evacuation"] = ["Flashlight", "Whistle", "Emergency Light", "Escape Rope"]
        else:
            supplies["Food (Ready-to-Eat)"] = _ready_to_eat
            supplies["Shelter"] = ["Tent", "Blanket", "Tarp"]
            supplies["Medical"] = ["First Aid Kit", "Common Medication"]
            supplies["Communication"] = ["Mobile Phone", "Power Bank", "Radio"]
            supplies["Tools"] = ["Flashlight", "Rope"]

        return supplies


aspects_def = AspectsDefinition()
