#!/bin/bash
set -e

cd /root/clawd
source .env/qwen-tts-env/bin/activate

REF_AUDIO="/root/clawd/media/voices/victoria_reference.wav"
REF_TEXT="so nice to finally meet you, I was worried that I had the wrong house or something because it took you so long to answer the door and it is so nice to meet you"
OUTDIR="/root/clawd/projects/microgpt-studio/audio"
SCRIPT="skills/longform-audio/scripts/generate_longform.py"

echo "=== Generating 7 microGPT explainer audios ==="

declare -a TITLES=(
  "01-intro-what-is-microgpt"
  "02-token-position-embeddings"
  "03-rms-normalization"
  "04-self-attention"
  "05-mlp-feed-forward"
  "06-output-and-training"
  "07-three-engines"
)

declare -a TEXTS=(
  "Hey! Welcome to microGPT Studio. I'm going to walk you through how a GPT works, layer by layer, using our tiny model as an example. This model has only five thousand parameters. GPT four has about one point eight trillion. But here's the thing, the algorithm is exactly the same. Same math, same architecture, just miniature scale. Our model reads sixteen characters at a time and learns to predict the next one. After a few hundred training steps, it starts generating fantasy names that actually sound real. Let's see how it does that."
  "The first step is turning characters into numbers the model can work with. Each character gets converted into a sixteen dimensional vector through the token embedding layer. The letter A becomes something like zero point three, minus zero point one, zero point seven, and so on. These numbers are learned during training, so similar characters end up with similar vectors. But there's a problem. Without position information, the model would see cat and tac as the same thing, just a bag of letters. So we add positional embeddings. Each of the sixteen positions in our context window gets its own learned vector. We add the token embedding and the position embedding together, and now each character knows both what it is and where it sits in the sequence."
  "Before we feed our data into the attention layer, we normalize it. This is called RMS Norm, which stands for Root Mean Square Normalization. Think of it like adjusting the volume on a microphone. No matter how loud or quiet the input is, normalization scales everything to a consistent level. Without this, the numbers flowing through the network could explode to millions or collapse to near zero, making training impossible. Modern GPTs like LLaMA use RMS Norm instead of the older Layer Norm because it's simpler and works just as well."
  "This is where the magic happens. Self attention is the core innovation of the transformer architecture. For each character position, we compute three things. A Query, which asks what am I looking for? A Key, which says what do I contain? And a Value, which provides what information do I offer? We compute the dot product of the Query with every Key from the past. This gives us attention scores, telling us how relevant each previous position is. Then we apply softmax to turn those scores into probabilities. Finally, we take a weighted sum of the Values using those probabilities. That's the attention output. Our model uses four attention heads, each operating on four dimensions. This lets the model attend to different patterns simultaneously. One head might track vowel patterns. Another might focus on consonant clusters. And a causal mask prevents peeking at future characters."
  "After attention gathers information from across the sequence, the MLP processes it. Think of it this way, attention collects the ingredients, and the MLP cooks the dish. It's a simple two layer network. First, it expands from sixteen dimensions to sixty four, which is four times wider. Then it applies a ReLU activation, which just zeros out any negative numbers. Finally, it compresses back down to sixteen dimensions. This expand, activate, compress pattern is where the model stores its learned knowledge about character patterns. Both the attention output and the MLP output use residual connections. That means we add the layer's input back to its output. This helps gradients flow during training and lets the model learn incremental refinements rather than complete transformations."
  "The final layer projects our sixteen dimensional representation into a probability distribution over all characters in the vocabulary. The model's prediction is basically saying, given everything I've seen so far, here's how likely each character is to come next. During training, we measure how wrong these predictions are using cross entropy loss. Then we run backpropagation, which automatically computes how much each of the five thousand weights contributed to the error. Finally, the Adam optimizer nudges every weight slightly in the right direction. Watch the loss curve in the app. You'll see it drop from around four, which is random guessing, down to below two, where the model starts producing recognizable patterns. Below one point five, the generated names look surprisingly real."
  "One cool thing about microGPT Studio is that we implemented the same algorithm three times. First in pure JavaScript, where every math operation is tracked for automatic differentiation. Second in Rust compiled to WebAssembly, which gives us two to five times the speed through zero cost abstractions. And third with WebGPU compute shaders, running massively parallel matrix operations on your GPU. You can switch between engines live and see the benchmark comparison. It's the same five thousand parameters, the same algorithm, just different ways to compute it. And that's really the whole story. Three hundred lines of code. Five thousand parameters. Same math as GPT four. The only difference is scale."
)

for i in "${!TITLES[@]}"; do
  OUTFILE="$OUTDIR/${TITLES[$i]}.ogg"
  if [ -f "$OUTFILE" ]; then
    echo "=== Skipping ${TITLES[$i]} (already exists) ==="
    continue
  fi
  echo ""
  echo "=== Generating ${TITLES[$i]} ($((i+1))/7) ==="
  echo "$(date)"
  python "$SCRIPT" "${TEXTS[$i]}" -o "$OUTFILE" \
    --ref-audio "$REF_AUDIO" \
    --ref-text "$REF_TEXT"
  echo "=== Done: ${TITLES[$i]} ==="
  echo "$(date)"
done

echo ""
echo "=== ALL DONE ==="
ls -lh "$OUTDIR"/*.ogg
