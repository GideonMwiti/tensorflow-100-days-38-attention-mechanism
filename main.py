import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# 1. Custom Bahdanau Attention Layer
class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(BahdanauAttention, self).__init__(**kwargs)
        self.W1 = tf.keras.layers.Dense(units, name="query_dense")
        self.W2 = tf.keras.layers.Dense(units, name="values_dense")
        self.V = tf.keras.layers.Dense(1, name="score_dense")

    def call(self, query, values):
        # query shape: (batch_size, hidden_size) -> expand to (batch_size, 1, hidden_size)
        query_with_time_axis = tf.expand_dims(query, 1)

        # score shape: (batch_size, seq_len, 1)
        # score = V * tanh(W1(query) + W2(values))
        score = self.V(tf.nn.tanh(self.W1(query_with_time_axis) + self.W2(values)))

        # attention_weights shape: (batch_size, seq_len, 1)
        attention_weights = tf.nn.softmax(score, axis=1)

        # context_vector shape: (batch_size, hidden_size)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)

        return context_vector, attention_weights

# 2. Sequence Reversal Dataset Generator
def generate_dataset(num_samples=400, seq_len=5, vocab_size=15):
    """Generates synthetic sequence pairs where the target is the reverse of the input.
    
    Vocabulary:
    - 0: <pad>
    - 1: <start>
    - 2: <end>
    - 3 to (vocab_size-1): valid integer tokens
    """
    np.random.seed(42)
    X = []
    Y_in = []
    Y_out = []
    
    for _ in range(num_samples):
        # Generate random input tokens
        inp = np.random.randint(3, vocab_size, size=(seq_len,))
        targ = inp[::-1] # Reverse
        
        # Decoder inputs starting with <start>
        targ_in = np.concatenate([[1], targ])
        # Decoder target output ending with <end>
        targ_out = np.concatenate([targ, [2]])
        
        X.append(inp)
        Y_in.append(targ_in)
        Y_out.append(targ_out)
        
    return np.array(X), np.array(Y_in), np.array(Y_out)

def main():
    print("====================================================")
    print("Project 38: Attention Mechanism Implementation")
    print("Goal: Build custom Bahdanau Attention for Seq2Seq alignment")
    print("====================================================\n")

    vocab_size = 15
    seq_len = 5
    latent_dim = 64

    # 1. Generate Dataset
    X, Y_in, Y_out = generate_dataset(num_samples=500, seq_len=seq_len, vocab_size=vocab_size)
    print(f"Generated {len(X)} sequence reversal training samples.")
    print(f"Sample Input:  {X[0]}")
    print(f"Sample TargIn: {Y_in[0]}")
    print(f"Sample TargOut:{Y_out[0]}")

    # 2. Define Model Layers
    print("\nInitializing model layers...")
    encoder_embedding = layers.Embedding(vocab_size, 32, name="enc_embedding")
    encoder_lstm = layers.LSTM(latent_dim, return_sequences=True, return_state=True, name="enc_lstm")
    
    decoder_embedding = layers.Embedding(vocab_size, 32, name="dec_embedding")
    decoder_lstm = layers.LSTM(latent_dim, return_state=True, name="dec_lstm")
    
    attention_layer = BahdanauAttention(latent_dim, name="attention_layer")
    dense_prediction = layers.Dense(vocab_size, name="dense_prediction")

    # Loss and Optimizer
    loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.005)

    # 3. Custom Training Step using tf.GradientTape
    @tf.function
    def train_step(inp, targ_in, targ_out):
        loss = 0
        with tf.GradientTape() as tape:
            # 1. Run Encoder
            enc_output, enc_h, enc_c = encoder_lstm(encoder_embedding(inp))
            dec_h, dec_c = enc_h, enc_c
            
            # 2. Loop through sequence steps to apply attention decoder
            for t in range(targ_in.shape[1]):
                # Current target input step
                dec_input = tf.expand_dims(targ_in[:, t], 1)
                dec_embedded = decoder_embedding(dec_input)
                
                # Decoder LSTM step
                dec_output, dec_h, dec_c = decoder_lstm(dec_embedded, initial_state=[dec_h, dec_c])
                
                # Compute Bahdanau Attention Context
                context_vector, _ = attention_layer(dec_output, enc_output)
                
                # Combine context and decoder output
                combined = tf.concat([dec_output, context_vector], axis=-1)
                
                # Predict logits
                predictions = dense_prediction(combined)
                
                # Calculate Step Loss
                loss += loss_object(targ_out[:, t], predictions)
                
        # Average loss
        batch_loss = (loss / int(targ_in.shape[1]))
        
        # Calculate gradients
        trainable_variables = (encoder_embedding.trainable_variables + 
                               encoder_lstm.trainable_variables + 
                               decoder_embedding.trainable_variables + 
                               decoder_lstm.trainable_variables + 
                               attention_layer.trainable_variables + 
                               dense_prediction.trainable_variables)
                               
        gradients = tape.gradient(loss, trainable_variables)
        optimizer.apply_gradients(zip(gradients, trainable_variables))
        return batch_loss

    # 4. Training Loop
    epochs = 60
    batch_size = 64
    losses = []
    
    print(f"\nTraining attention-based Seq2Seq model (Epochs: {epochs}, Batch Size: {batch_size})...")
    
    num_batches = len(X) // batch_size
    for epoch in range(epochs):
        epoch_loss = 0
        # Shuffle dataset
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        X_shuf, Y_in_shuf, Y_out_shuf = X[indices], Y_in[indices], Y_out[indices]
        
        for batch in range(num_batches):
            start = batch * batch_size
            end = start + batch_size
            
            batch_loss = train_step(X_shuf[start:end], Y_in_shuf[start:end], Y_out_shuf[start:end])
            epoch_loss += batch_loss.numpy()
            
        epoch_loss /= num_batches
        losses.append(epoch_loss)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} - Loss: {epoch_loss:.4f}")

    # 5. Autoregressive Inference & Attention Matrix Capture
    def translate_and_capture_attention(input_seq):
        """Translates (reverses) the input sequence and captures the attention weights matrix."""
        # Reshape input seq to (1, seq_len)
        inp = tf.expand_dims(input_seq, 0)
        
        # Encoder forward
        enc_output, enc_h, enc_c = encoder_lstm(encoder_embedding(inp))
        dec_h, dec_c = enc_h, enc_c
        
        # Target token starts with <start> (1)
        target_seq = tf.expand_dims([1], 0)
        
        decoded_tokens = []
        attention_matrix = []
        
        # Decode up to max length (seq_len + 1)
        for _ in range(seq_len + 1):
            dec_embedded = decoder_embedding(target_seq)
            
            # Decoder forward
            dec_output, dec_h, dec_c = decoder_lstm(dec_embedded, initial_state=[dec_h, dec_c])
            
            # Calculate Attention
            context_vector, attention_weights = attention_layer(dec_output, enc_output)
            
            # Save weights slice: shape (seq_len,)
            attention_matrix.append(attention_weights[0, :, 0].numpy())
            
            # Predict next token
            combined = tf.concat([dec_output, context_vector], axis=-1)
            predictions = dense_prediction(combined)
            
            # Greedy argmax
            predicted_id = tf.argmax(predictions, axis=-1).numpy()[0]
            
            decoded_tokens.append(predicted_id)
            
            if predicted_id == 2: # <end>
                break
                
            # Set predicted token as next step input
            target_seq = tf.expand_dims([predicted_id], 0)
            
        return decoded_tokens, np.array(attention_matrix)

    # Test on custom sequences
    test_cases = [
        np.array([4, 12, 5, 9, 3]),
        np.array([14, 7, 10, 8, 13])
    ]
    
    print("\nEvaluating test sequence reversals and extracting alignment weights:")
    plots_data = []
    
    for idx, test_seq in enumerate(test_cases):
        pred_tokens, att_matrix = translate_and_capture_attention(test_seq)
        
        # Clean decoded output tokens representation
        clean_pred = [t for t in pred_tokens if t != 2] # omit end token for simple visual
        
        print(f"\nTest {idx+1}:")
        print(f"Input Sequence:  {test_seq.tolist()}")
        print(f"Reversed Output: {clean_pred}")
        
        plots_data.append((test_seq, pred_tokens, att_matrix))

    # 6. Save Plot visualizer containing loss curves and attention heatmaps
    print("\nGenerating attention visualization panel...")
    fig = plt.figure(figsize=(15, 5))
    
    # 1 row, 3 subplots: [0] Loss curve, [1] Heatmap test 1, [2] Heatmap test 2
    ax_loss = fig.add_subplot(1, 3, 1)
    ax_loss.plot(losses, color="#e74c3c", linewidth=2.5)
    ax_loss.set_title("Training Loss Convergence", fontsize=11, fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epochs")
    ax_loss.set_ylabel("Crossentropy Loss")
    ax_loss.grid(True, alpha=0.3)
    
    for idx, (inp, pred, att) in enumerate(plots_data):
        ax_heat = fig.add_subplot(1, 3, idx + 2)
        
        # Generate labels strings
        x_labels = [str(x) for x in inp]
        # Target labels include start token or words
        y_labels = [str(y) if y != 2 else "<end>" for y in pred]
        
        # Plot attention weights heatmap
        im = ax_heat.imshow(att, cmap="plasma", aspect="auto")
        
        # Add labels
        ax_heat.set_xticks(np.arange(len(x_labels)))
        ax_heat.set_yticks(np.arange(len(y_labels)))
        ax_heat.set_xticklabels(x_labels)
        ax_heat.set_yticklabels(y_labels)
        
        ax_heat.set_title(f"Test {idx+1} Attention Alignment", fontsize=11, fontweight="bold", pad=10)
        ax_heat.set_xlabel("Input Sequence Token IDs")
        ax_heat.set_ylabel("Decoder Output Step")
        
        # Add values annotation in each cell
        for i in range(att.shape[0]):
            for j in range(att.shape[1]):
                text_color = "w" if att[i, j] > 0.4 else "y" if att[i, j] > 0.1 else "#7f8c8d"
                ax_heat.text(j, i, f"{att[i, j]:.2f}", ha="center", va="center", color=text_color, fontweight="semibold")
                
        fig.colorbar(im, ax=ax_heat, shrink=0.85)

    plt.tight_layout()
    output_filename = "attention_mechanism_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\nSuccess! Attention results visual panel saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
