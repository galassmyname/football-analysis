// Étape 3 : l'utilisateur regarde les mosaïques de maillots et donne un nom à chaque groupe.
// Plusieurs groupes peuvent avoir le même nom (ex. rouge et orange = « rouges »).
// « ignorer » = groupe exclu des statistiques (entraîneurs, arbitres…).
import { useEffect, useState } from 'react'
import { api } from './api.js'

export default function Equipes({ video, onFini, onErreur }) {
  const [groupes, setGroupes] = useState([])
  const [noms, setNoms] = useState({})               // groupe -> nom d'équipe
  const [vitesseMax, setVitesseMax] = useState(36)

  useEffect(() => {
    api
      .groupes(video.nom)
      .then((g) => {
        setGroupes(g)
        setNoms(Object.fromEntries(g.map(({ groupe }) => [groupe, `equipe_${groupe}`])))
      })
      .catch((e) => onErreur(e.message))
  }, [video.nom, onErreur])

  const enregistrer = async () => {
    // { "rouges": [1, 3], "jaunes": [0], ... } : le format attendu par la config
    const equipes = {}
    for (const [groupe, nom] of Object.entries(noms)) {
      const cle = nom.trim() || `equipe_${groupe}`
      equipes[cle] = [...(equipes[cle] ?? []), Number(groupe)]
    }
    try {
      await api.equipes(video.nom, equipes, vitesseMax)
      onFini()
    } catch (e) {
      onErreur(e.message)
    }
  }

  return (
    <section>
      <h2>3. Nommer les équipes</h2>
      <p>
        Donne le même nom aux groupes de la même équipe. Écris <code>ignorer</code> pour les groupes à exclure
        (entraîneurs, arbitres…).
      </p>
      <datalist id="noms-equipes">
        <option value="ignorer" />
      </datalist>
      <div className="groupes">
        {groupes.map(({ groupe, image }) => (
          <div key={groupe} className="groupe">
            <label>
              Groupe {groupe} :{' '}
              <input
                list="noms-equipes"
                value={noms[groupe] ?? ''}
                onChange={(e) => setNoms({ ...noms, [groupe]: e.target.value })}
              />
            </label>
            <img src={image} alt={`groupe ${groupe}`} />
          </div>
        ))}
      </div>
      <p>
        Vitesse maximale plausible (km/h) :{' '}
        <input type="number" min="10" max="45" value={vitesseMax} onChange={(e) => setVitesseMax(Number(e.target.value))} />{' '}
        <span className="note">enfants ≈ 25, amateurs ≈ 32, pros ≈ 36. Au-delà : erreur de suivi retirée.</span>
      </p>
      <button onClick={enregistrer} disabled={groupes.length === 0}>Enregistrer et continuer →</button>
    </section>
  )
}
