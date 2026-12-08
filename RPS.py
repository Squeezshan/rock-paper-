# Adaptive multi-strategy Rock Paper Scissors player.

MOVES = ("R", "P", "S")
BEAT = {"R": "P", "P": "S", "S": "R"}


def _predict_opp_markov(opp_history):
    """Predict the opponent's next move using the longest matching history suffix."""
    n = len(opp_history)
    for length in range(min(5, n - 1), 0, -1):
        suffix = opp_history[-length:]
        for idx in range(n - length - 1, -1, -1):
            if opp_history[idx:idx + length] == suffix:
                return opp_history[idx + length]
    return "R"


def _predict_my_2gram(my_history, my_pairs):
    """Predict Abbey's response from our own 2-gram transition counts."""
    if not my_history:
        return "P"
    last = my_history[-1]
    best_next = max(MOVES, key=lambda move: my_pairs[last + move])
    return BEAT[best_next]


def player(prev_play, opponent_history=[], state={}):
    """Return the next RPS move using decayed scoring over multiple predictors."""
    if prev_play == "":
        opponent_history.clear()
        state.clear()
        state["my_history"] = []
        state["my_pairs"] = {a + b: 0 for a in MOVES for b in MOVES}
        state["my_prev_opp"] = {
            a: {b: 0.0 for b in MOVES}
            for a in MOVES
        }
        state["scores"] = {
            "opp_markov": 0.0,
            "beat_my_last": 0.0,
            "beat_my_freq10": 0.0,
            "beat_my_2gram": 0.0,
            "my_prev_to_opp": 0.0,
        }
        state["last_preds"] = None
    else:
        opponent_history.append(prev_play)
        my_history = state["my_history"]
        if len(my_history) >= 2:
            prev_my = my_history[-2]
            for move in MOVES:
                state["my_prev_opp"][prev_my][move] *= 0.85
            state["my_prev_opp"][prev_my][prev_play] += 1.0

        last_preds = state["last_preds"]
        if last_preds is not None:
            scores = state["scores"]
            for name, pred_opp in last_preds.items():
                candidate = BEAT[pred_opp]
                if BEAT[prev_play] == candidate:
                    reward = 1.0
                elif BEAT[candidate] == prev_play:
                    reward = -1.0
                else:
                    reward = 0.0
                scores[name] = scores[name] * 0.9 + reward

    my_history = state["my_history"]
    my_pairs = state["my_pairs"]

    freq10 = "R"
    if my_history:
        recent = my_history[-10:]
        freq10 = max(MOVES, key=recent.count)

    my_prev_pred = "R"
    if my_history:
        counts = state["my_prev_opp"][my_history[-1]]
        my_prev_pred = max(MOVES, key=lambda move: counts[move])

    preds = {
        "opp_markov": _predict_opp_markov(opponent_history),
        "beat_my_last": BEAT[my_history[-1]] if my_history else "P",
        "beat_my_freq10": BEAT[freq10],
        "beat_my_2gram": _predict_my_2gram(my_history, my_pairs),
        "my_prev_to_opp": my_prev_pred,
    }

    best_predictor = max(state["scores"], key=lambda name: state["scores"][name])
    guess = BEAT[preds[best_predictor]]

    if my_history:
        my_pairs[my_history[-1] + guess] += 1
    my_history.append(guess)
    state["last_preds"] = preds

    return guess

