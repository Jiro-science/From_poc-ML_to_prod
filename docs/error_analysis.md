# Analyse des erreurs

Généré par `scripts/analyze_errors.py` sur la validation (577 questions), pour la version en production de chaque modèle. Tags affichés : au moins 10 questions.

## TF-IDF + régression logistique — tfidf v1

- Tag n°1 juste : **65 %** ; un vrai tag parmi les 3 premiers : **76 %**.
- Au seuil 0.20 : 1.2 tags suggérés par question, pour 1.4 vrais tags.

**Tags les moins bien retrouvés**

| tag | questions | rappel |
|---|---|---|
| `vb.net` | 11 | 18 % |
| `c` | 16 | 25 % |
| `objective-c` | 18 | 28 % |
| `arrays` | 12 | 33 % |
| `.net` | 32 | 34 % |
| `html` | 21 | 43 % |
| `ruby-on-rails` | 13 | 46 % |
| `css` | 15 | 47 % |

**Tags les mieux retrouvés**

| tag | questions | rappel |
|---|---|---|
| `eclipse` | 10 | 100 % |
| `php` | 67 | 79 % |
| `jquery` | 35 | 71 % |
| `sql-server` | 10 | 70 % |
| `android` | 18 | 67 % |

**Confusions les plus fréquentes** (quand le tag n°1 est faux)

| vrai tag | tag n°1 proposé | nombre |
|---|---|---|
| `java` | `c#` | 11 |
| `java` | `php` | 9 |
| `c++` | `c#` | 8 |
| `.net` | `c#` | 7 |
| `asp.net` | `c#` | 6 |
| `c` | `c#` | 5 |
| `python` | `c#` | 5 |
| `algorithm` | `c#` | 4 |

**Le score du tag n°1 est-il fiable ?**

| score du tag n°1 | questions | tag n°1 juste |
|---|---|---|
| 0 % à 50 % | 309 | 38 % |
| 50 % à 80 % | 130 | 92 % |
| 80 % à 90 % | 52 | 96 % |
| 90 % à 100 % | 86 | 100 % |

## Transformer (MPNet fine-tuné) — transformer v2

- Tag n°1 juste : **71 %** ; un vrai tag parmi les 3 premiers : **84 %**.
- Au seuil 0.65 : 1.5 tags suggérés par question, pour 1.4 vrais tags.

**Tags les moins bien retrouvés**

| tag | questions | rappel |
|---|---|---|
| `vb.net` | 11 | 18 % |
| `.net` | 32 | 31 % |
| `html` | 21 | 38 % |
| `css` | 15 | 47 % |
| `arrays` | 12 | 50 % |
| `asp.net-mvc` | 18 | 61 % |
| `objective-c` | 18 | 61 % |
| `c` | 16 | 62 % |

**Tags les mieux retrouvés**

| tag | questions | rappel |
|---|---|---|
| `eclipse` | 10 | 100 % |
| `ruby-on-rails` | 13 | 85 % |
| `iphone` | 37 | 84 % |
| `php` | 67 | 84 % |
| `jquery` | 35 | 77 % |

**Confusions les plus fréquentes** (quand le tag n°1 est faux)

| vrai tag | tag n°1 proposé | nombre |
|---|---|---|
| `java` | `php` | 5 |
| `c#` | `.net` | 5 |
| `.net` | `java` | 4 |
| `.net` | `c#` | 4 |
| `asp.net` | `c#` | 4 |
| `c#` | `java` | 4 |
| `jquery` | `html` | 3 |
| `python` | `java` | 3 |

**Le score du tag n°1 est-il fiable ?**

| score du tag n°1 | questions | tag n°1 juste |
|---|---|---|
| 0 % à 50 % | 36 | 25 % |
| 50 % à 80 % | 56 | 38 % |
| 80 % à 90 % | 53 | 36 % |
| 90 % à 100 % | 432 | 83 % |
