# TP2 · Modèles génératifs avec PyTorch

Ouvrir [TP2_Modeles_Generatifs_Complet.ipynb](TP2_Modeles_Generatifs_Complet.ipynb) dans VS Code. Avec les extensions Python et Jupyter, sélectionner le noyau **Python 3.12 (TP2 PyTorch)** ou l’interpréteur `.venv\Scripts\python.exe`. Utiliser **Tout exécuter** pour reproduire l’expérience depuis le début.

## Supports du professeur

Les deux notebooks fournis décrivent le parcours MNIST. Le PDF *Part 2 – IA Générative Multi-Modale – Modèles génératifs V4* présente le classifieur et l’autoencodeur (diapositives 15 à 22), le VAE (24 à 37), le GAN (38 à 43) et l’ajout de bruit pour la diffusion (44 à 47). Le notebook commenté détaille aussi le prototype par moyenne latente, l’entraînement du U-Net et la génération par diffusion inverse. La [vidéo du professeur](https://www.youtube.com/watch?v=YLUX_15-Y0E) n’a pas pu être consultée, car la page YouTube n’a pas pu être chargée pendant la consultation.

| Modèle | Époques | Pixels | Objectif |
| --- | ---: | --- | --- |
| Classifieur | 3 | [0, 1] | Entropie croisée, accuracy sur le test |
| Autoencodeur | 5 | [0, 1] | MSE de reconstruction, latent de dimension 2 |
| VAE | 20 | [0, 1] | Reconstruction binaire + KL, latent de dimension 2, β = 1 |
| GAN | 20 | [−1, 1] | BCE avec logits, bruit de dimension 100 |
| Diffusion | 20 | [−1, 1] | MSE de prédiction du bruit, calendrier cosinus de 200 pas |

Tous les entraînements utilisent les 60 000 images d’entraînement et des lots de 128. Le notebook conserve un seul entraînement du GAN. Il enregistre ses grilles par époque dans `images_generees/` et les poids du générateur dans `generator_mnist.pt`.

## Réinstallation sous Windows

L’environnement local a été créé avec Python 3.12 et les versions fixées dans [requirements.txt](requirements.txt). Pour le recréer sur une machine CPU où Python 3.12 est installé, lancer depuis le dossier du TP dans le terminal intégré de VS Code.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name tp2-pytorch --display-name "Python 3.12 (TP2 PyTorch)"
```

Sur une machine équipée de CUDA, installer les variantes CUDA correspondantes de PyTorch et torchvision à la place des variantes CPU. Le notebook vérifie `torch.cuda.is_available()` au démarrage. Au premier lancement, torchvision télécharge MNIST dans `data/`. Sur CPU, la diffusion peut prendre beaucoup de temps. Elle affiche l’avancement tous les 100 lots et la MSE à la fin de chaque époque.

## Résultats de l’exécution locale

Exécution sur un Intel Core i7-8665U avec PyTorch 2.10.0 CPU et le jeu MNIST complet.

- **Classifieur** · 96,37 % sur le test, soit 9 637 bonnes prédictions sur 10 000.
- **Autoencodeur** · MSE d’entraînement de 0,0656 à 0,0457. La figure montre les traits lissés par la compression et le prototype du chiffre 1.
- **VAE** · Perte finale de 142,98 par image, dont 136,56 pour la reconstruction et 6,42 pour la divergence KL.
- **GAN** · Après 20 époques, perte de 0,4814 pour le discriminateur et de 1,4691 pour le générateur. Les formes deviennent plus lisibles dans les grilles intermédiaires. La grille finale de 16 nouveaux chiffres contient encore du bruit et quelques formes ambiguës.
- **Diffusion** · La figure du bruit progressif est enregistrée. La première époque s’est terminée avec une MSE de 0,1149. Au dernier contrôle, le noyau utilisait encore le CPU, mais le journal n’avait fourni aucun nouveau jalon après le lot 100 sur 469 de la deuxième époque. La courbe finale et la grille de diffusion inverse restent à produire.

Un verrou Windows sur le fichier a interrompu la première session avant l’entraînement du GAN. Les sorties des trois premières parties sont conservées. L’exécution a repris au début du GAN dans un nouveau noyau, avec la graine 42 prévue par ce bloc.
