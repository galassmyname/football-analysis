// Suivi d'un calcul en arrière-plan : on demande l'état à l'API toutes les 2 secondes (« polling »).
import { useEffect, useState } from 'react'
import { api } from './api.js'

export default function Job({ id, onFini, onErreur }) {
  const [etat, setEtat] = useState(null)

  useEffect(() => {
    let actif = true
    const verifier = async () => {
      try {
        const e = await api.job(id)
        if (!actif) return
        setEtat(e)
        if (e.statut === 'termine') onFini?.()
        else if (e.statut === 'erreur') onErreur?.(`Échec à l'étape « ${e.journal.at(-1)?.etape} » (voir le journal)`)
        else setTimeout(verifier, 2000)
      } catch (err) {
        if (actif) onErreur?.(err.message)
      }
    }
    verifier()
    return () => {
      actif = false            // la page a changé : on arrête de demander
    }
  }, [id]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!etat) return <p>Démarrage…</p>
  const pourcent = Math.round((100 * etat.fait) / etat.total)
  return (
    <div className="job">
      <div className="barre">
        <div style={{ width: `${pourcent}%` }} />
      </div>
      <p>
        {etat.statut === 'en_cours' && `⏳ ${etat.etape}… (${etat.fait}/${etat.total})`}
        {etat.statut === 'termine' && `✓ Terminé (${etat.total}/${etat.total})`}
        {etat.statut === 'erreur' && '✗ Erreur'}
      </p>
      <details open={etat.statut === 'erreur'}>
        <summary>Journal (sortie des scripts)</summary>
        {etat.journal.map((j) => (
          <div key={j.etape}>
            <strong>{j.code === 0 ? '✓' : '✗'} {j.etape}</strong>
            <pre>{j.sortie.join('\n')}</pre>
          </div>
        ))}
      </details>
    </div>
  )
}
