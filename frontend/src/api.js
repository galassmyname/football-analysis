// Toutes les communications avec le serveur FastAPI sont ici.
// fetch() envoie une requête HTTP ; on vérifie la réponse et on renvoie le JSON.

async function appel(chemin, options = {}) {
  const reponse = await fetch(chemin, options)
  let donnees = null
  try {
    donnees = await reponse.json()
  } catch {
    donnees = null
  }
  if (!reponse.ok) {
    // FastAPI met le message d'erreur dans « detail »
    const message = donnees?.detail ? JSON.stringify(donnees.detail) : reponse.statusText
    throw new Error(`${reponse.status} : ${message}`)
  }
  return donnees
}

const json = (corps) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(corps),
})

const v = (nom) => `/api/videos/${encodeURIComponent(nom)}`

export const api = {
  listeVideos: () => appel('/api/videos'),
  deposer: (fichier) => {
    const formulaire = new FormData()
    formulaire.append('fichier', fichier)
    return appel('/api/videos', { method: 'POST', body: formulaire })
  },
  etat: (nom) => appel(v(nom)),
  urlImage: (nom, n) => `${v(nom)}/image/${n}`,
  etape1: (nom, k) => appel(`${v(nom)}/etape1`, json({ k })),
  job: (id) => appel(`/api/jobs/${id}`),
  groupes: (nom) => appel(`${v(nom)}/groupes`),
  equipes: (nom, equipes, vitesseMax) =>
    appel(`${v(nom)}/equipes`, json({ equipes, vitesse_max_kmh: vitesseMax })),
  modeles: () => appel('/api/modeles'),
  reperes: (nom, modele) => appel(`${v(nom)}/reperes?modele=${modele}`),
  calibrer: (nom, image, points) => appel(`${v(nom)}/calibration`, json({ image, points })),
  etape2: (nom, image) => appel(`${v(nom)}/etape2`, json({ image })),
  resultats: (nom) => appel(`${v(nom)}/resultats`),
}
