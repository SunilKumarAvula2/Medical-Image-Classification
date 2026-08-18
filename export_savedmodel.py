import tensorflow as tf
m = tf.keras.models.load_model('models/mobilenet.keras')
m.export('models/saved_model')
print('Exported SavedModel to models/saved_model')