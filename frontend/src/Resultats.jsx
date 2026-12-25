// Étape 7.3 : affichage de tous les résultats d'une vidéo.
// Les données viennent de GET /api/videos/{nom}/resultats (JSON + adresses des images).
import { useEffect, useMemo, useState } from 'react'
import { api } from './api.js'

const COULEURS = { jaunes: '#f5c400', rouges: '#d32f2f' }
const couleur = (equipe) => COULEURS[equipe] ?? '#607d8b'

const COLONNES = [
  ['id', 'ID'], ['equipe', 'Équipe'], ['duree_s', 'Présence (s)'], ['distance_m', 'Distance (m)'],
  ['vitesse_moy_kmh', 'V. moy (km/h)'], ['vitesse_max_kmh', 'V. max (km/h)'], ['m_marche', 'Marche (m)'],
  ['m_trot', 'Trot (m)'], ['m_course', 'Course (m)'], ['m_sprint', 'Sprint (m)'], ['sprints', 'Sprints'],
]

export default function Resultats({ video, onErreur }) {
  const [r, setR] = useState(null)
  const [tri, setTri] = useState({ col: 'distance_m', desc: true })

  useEffect(() => {
    api.resultats(video.nom).then(setR).catch((e) => onErreur(e.message))
  }, [video.nom, onErreur])

  // Tri du tableau quand on clique sur un en-tête
  const joueurs = useMemo(() => {
    if (!r) return []
    return [...r.joueurs].sort((a, b) => {
      const va = a[tri.col], vb = b[tri.col]
      const comp = typeof va === 'string' ? va.localeCompare(vb) : va - vb
      return tri.desc ? -comp : comp
    })
  }, [r, tri])

  if (!r) return <p>Chargement des résultats…</p>
  const poss = r.possession
  const partBallon = poss.images_total ? poss.images_ballon_vu / poss.images_total : 0
  // Part des images (ballon vu) où un joueur l'a vraiment dans les pieds
  const partControle = poss.images_ballon_vu ? (poss.images_porteur ?? 0) / poss.images_ballon_vu : 0
  const suspectes = r.joueurs.filter((j) => j.suspecte).length

  return (
    <div className="resultats">
      <h3>Équipes</h3>
      <div className="cartes">
        {r.equipes.map((e) => (
          <div key={e.equipe} className="carte" style={{ borderTopColor: couleur(e.equipe) }}>
            <h4>{e.equipe}</h4>
            <p className="chiffre">{e.m_par_min} <small>m/min par joueur</small></p>
            <p>{e.distance_m} m au total · {e.pistes} pistes</p>
            <p>vitesse max {e.vitesse_max_kmh} km/h</p>
          </div>
        ))}
      </div>
      <p className="note">
        « m/min » = intensité : comparable même si les joueurs n'ont pas été filmés aussi longtemps.
        Une « piste » est un joueur suivi sans interruption : un même joueur peut en avoir plusieurs.
        {suspectes > 0 && ` ${suspectes} piste(s) suspecte(s) (trop de vitesses impossibles) exclue(s) des totaux.`}
      </p>

      {poss.par_equipe && (
        <>
          <h3>Possession</h3>
          <div className="possession">
            {Object.entries(poss.par_equipe).map(([eq, part]) => (
              <div key={eq} style={{ width: `${part * 100}%`, background: couleur(eq) }}>
                {eq} {Math.round(part * 100)} %
              </div>
            ))}
          </div>
          <p className="note">
            Ballon vu sur {Math.round(partBallon * 100)} % des images, contrôlé par un joueur
            sur {Math.round(partControle * 100)} % de celles-ci.
            {(partBallon < 0.5 || partControle < 0.3) && (
              <strong className="attention"> Attention : possession peu fiable (ballon rarement détecté ou rarement près d'un joueur).</strong>
            )}
            {' '}Suppose un match à un seul ballon, au sol.
          </p>
          {r.passes.length > 0 && (
            <details>
              <summary>{r.passes.length} changement(s) de porteur</summary>
              <table>
                <thead><tr><th>Temps (s)</th><th>De</th><th>Vers</th><th>Résultat</th></tr></thead>
                <tbody>
                  {r.passes.map((p, i) => (
                    <tr key={i}><td>{p.temps_s}</td><td>{p.de} ({p.equipe_de})</td><td>{p.vers} ({p.equipe_vers})</td><td>{p.resultat}</td></tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
        </>
      )}

      {r.images.vue2d && (
        <>
          <h3>Vue de dessus</h3>
          <video className="large" src={r.images.vue2d} controls muted loop />
        </>
      )}

      <h3>Joueurs (cliquer sur un titre pour trier)</h3>
      <div className="defile">
        <table className="joueurs">
          <thead>
            <tr>
              {COLONNES.map(([cle, titre]) => (
                <th key={cle} onClick={() => setTri({ col: cle, desc: tri.col === cle ? !tri.desc : true })}>
                  {titre}{tri.col === cle ? (tri.desc ? ' ▼' : ' ▲') : ''}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {joueurs.map((j) => (
              <tr key={j.id} className={j.suspecte ? 'suspecte' : ''} title={j.suspecte ? 'piste suspecte' : ''}>
                {COLONNES.map(([cle]) => (
                  <td key={cle}>
                    {cle === 'equipe' ? <span className="pastille" style={{ background: couleur(j.equipe) }} /> : null}
                    {j[cle]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {[
        ['heatmap_equipes', 'Heatmaps par équipe'],
        ['positions_moyennes', 'Positions moyennes'],
        ['vitesses', 'Distances et vitesses'],
        ['heatmap_joueurs', 'Heatmaps individuelles'],
        ['possession', 'Frise de possession'],
      ].map(([cle, titre]) =>
        r.images[cle] ? (
          <div key={cle}>
            <h3>{titre}</h3>
            <img className="large" src={r.images[cle]} alt={titre} />
          </div>
        ) : null,
      )}
    </div>
  )
}
