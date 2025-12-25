# AttentionResNet — Image Captioning (ResNet50 + RNN + Attention)

Ce dépôt contient le **TP Attention : Image Captioning avec RNN et mécanisme d’attention sur ResNet50**.  
Objectif : générer automatiquement une **légende textuelle** à partir d’une image.

## Dataset
- **Flickr30k** : images + descriptions (captions)
- Les annotations ont été converties en format compatible `torchvision.datasets.Flickr30k` (`results_20130124.token`).
- **Word2Vec GoogleNews (300d)** : embeddings pré-entraînés utilisés pour représenter les mots.

## Approche
- **ResNet50 pré-entraîné (ImageNet)** utilisé comme extracteur de caractéristiques (couches FC retirées).
- **Freeze** des poids du CNN pour accélérer l’entraînement et stabiliser le modèle.
- **Module d’attention** calculant un vecteur de contexte à partir des features convolutionnelles et de l’état caché.
- **LSTMWithAttention** : LSTM personnalisé intégrant le contexte attentionnel dans les portes (i, f, o, c).
- **Scheduler StepLR** + suivi avec **TensorBoard**.

## Contenu du dépôt
- `Attention_with_RNN.ipynb` : notebook complet (chargement des données, embeddings, modèle, entraînement, génération).
- `TP_Attention/` : rapport du TP.

## Exécution 
1. Ouvrir le notebook `Attention_with_RNN.ipynb`
2. Vérifier les chemins :
   - Flickr30k : `/kaggle/input/flickr30k`
   - Word2Vec : `/kaggle/input/google-word2vec/GoogleNews-vectors-negative300.bin`
3. Lancer les cellules dans l’ordre
4. Visualiser les logs TensorBoard :
   - `runs/` (loss train/test, etc.)
