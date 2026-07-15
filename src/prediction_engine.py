# Rules layer: maps a predicted class + confidence into a freshness score and recommendation.
# This is NOT machine learning — just a lookup table + simple logic.

FRESHNESS_RULES = {
    "unripe": {
        "score": 40,
        "recommendation": "Not ready yet — wait a few days before eating."
    },
    "ripe": {
        "score": 90,
        "recommendation": "Perfect for eating right now."
    },
    "overripe": {
        "score": 60,
        "recommendation": "Still edible, best used for baking (banana bread) or smoothies."
    },
    "rotten": {
        "score": 10,
        "recommendation": "Discard — not safe to eat."
    }
}

def get_prediction_details(predicted_class, confidence):
    """
    Takes the model's raw output (class + confidence) and returns
    the full result the app will show the user.
    """
    rules = FRESHNESS_RULES[predicted_class]

    result = {
        "label": predicted_class,
        "confidence": round(confidence * 100, 1),
        "freshness_score": rules["score"],
        "recommendation": rules["recommendation"]
    }

    # Low-confidence caveat — worth flagging if the model isn't sure
    if confidence < 0.70:
        result["warning"] = "Model isn't fully confident — result may be inaccurate."

    return result


if __name__ == "__main__":
    # Quick manual test with fake values
    test_result = get_prediction_details("overripe", 0.87)
    print(test_result)

    test_result_low_conf = get_prediction_details("rotten", 0.55)
    print(test_result_low_conf)