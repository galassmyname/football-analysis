// Page principale : un assistant en 5 étapes.
//   1. Vidéo        choisir ou déposer une vidéo
//   2. Analyse 1    détection, tracking, équipes, filtre terrain (calcul long : barre de progression)
//   3. Équipes      donner un nom à chaque groupe de maillots
//   4. Calibration  cliquer les repères du terrain sur une image
//   5. Analyse 2    mètres, stats, heatmaps
//   6. Résultats    tableaux, possession, vue de dessus, heatmaps
import { useEffect, useState } from 'react'
import { api } from './api.js'
import Calibration from './Calibration.jsx'
import Equipes from './Equipes.jsx'
import Job from './Job.jsx'
import Resultats from './Resultats.jsx'

const ETAPES = ['Vidéo', 'Analyse 1', 'Équipes', 'Calibration', 'Analyse 2', 'Résultats']

export default function App() {
  const [etape, setEtape] = useState(0)
  const [video, setVideo] = useState(null)      // infos de la vidéo choisie (renvoyées par l'API)
  const [erreur, setErreur] = useState(null)

  // Recharge l'état de la vidéo (quelles étapes sont déjà faites)
  const rafraichir = async (nom) => {
    try {
      setVideo(await api.etat(nom))
    } catch (e) {
      setErreur(e.message)
    }
  }

  const fait = video?.etapes_faites ?? {}
  const statut = [
    Boolean(video),
    fait.etape1,
    fait.equipes,
    (fait.calibration ?? []).length > 0,
    fait.etape2,
    fait.etape2,
  ]

  return (
    <div className="page">
      <header>
        <h1>⚽ Football Analysis</h1>
        {video && (
          <span className="video-active">
            {video.nom} · {video.duree_s} s · {video.fps} fps · {video.largeur}×{video.hauteur}
          </span>
        )}
      </header>

      <nav className="etapes">
        {ETAPES.map((nom, i) => (
          <button
            key={nom}
            className={`${i === etape ? 'active' : ''} ${statut[i] ? 'faite' : ''}`}
            disabled={i > 0 && !video}
            onClick={() => setEtape(i)}
          >
            {statut[i] ? '✓ ' : `${i + 1}. `}
            {nom}
          </button>
        ))}
      </nav>

      {erreur && (
        <p className="erreur" onClick={() => setErreur(null)}>
          {erreur} (cliquer pour fermer)
        </p>
      )}

      <main>
        {etape === 0 && (
          <ChoixVideo
            onChoix={async (nom) => {
              await rafraichir(nom)
              setEtape(1)
            }}
            onErreur={setErreur}
          />
        )}
        {etape === 1 && video && (
          <Analyse1 video={video} onFini={() => rafraichir(video.nom).then(() => setEtape(2))} onErreur={setErreur} />
        )}
        {etape === 2 && video && (
          <Equipes video={video} onFini={() => rafraichir(video.nom).then(() => setEtape(3))} onErreur={setErreur} />
        )}
        {etape === 3 && video && (
          <Calibration video={video} onFini={() => rafraichir(video.nom).then(() => setEtape(4))} onErreur={setErreur} />
        )}
        {etape === 4 && video && (
          <Analyse2 video={video} onFini={() => rafraichir(video.nom).then(() => setEtape(5))} onErreur={setErreur} />
        )}
        {etape === 5 && video && (
          <section>
            <h2>6. Résultats : {video.nom}</h2>
            <Resultats video={video} onErreur={setErreur} />
          </section>
        )}
      </main>
    </div>
  )
}

function ChoixVideo({ onChoix, onErreur }) {
  const [videos, setVideos] = useState([])
  const [envoi, setEnvoi] = useState(false)

  useEffect(() => {
    api.listeVideos().then(setVideos).catch((e) => onErreur(e.message))
  }, [onErreur])

  const deposer = async (evenement) => {
    const fichier = evenement.target.files[0]
    if (!fichier) return
    setEnvoi(true)
    try {
      const infos = await api.deposer(fichier)
      onChoix(infos.nom)
    } catch (e) {
      onErreur(e.message)
    } finally {
      setEnvoi(false)
    }
  }

  return (
    <section>
      <h2>1. Choisir une vidéo</h2>
      <label className="depot">
        {envoi ? 'Envoi en cours…' : 'Déposer une nouvelle vidéo (mp4, mov, avi, mkv)'}
        <input type="file" accept="video/*" onChange={deposer} disabled={envoi} hidden />
      </label>
      <p>Ou reprendre une vidéo déjà présente :</p>
      <ul className="liste">
        {videos.map((nom) => (
          <li key={nom}>
            <button onClick={() => onChoix(nom)}>{nom}</button>
          </li>
        ))}
        {videos.length === 0 && <li>(aucune vidéo dans data/videos)</li>}
      </ul>
      <p className="note">
        Conseil : un clip court (10 à 30 s). Sur un PC sans carte graphique, le suivi traite environ
        3 à 4 images par seconde.
      </p>
    </section>
  )
}

function Analyse1({ video, onFini, onErreur }) {
  const [k, setK] = useState(4)
  const [job, setJob] = useState(null)

  const lancer = async () => {
    try {
      setJob((await api.etape1(video.nom, k)).job)
    } catch (e) {
      onErreur(e.message)
    }
  }

  return (
    <section>
      <h2>2. Détection, suivi et équipes</h2>
      {video.etapes_faites?.etape1 && <p className="ok">Déjà faite pour cette vidéo. Tu peux la relancer ou passer à la suite.</p>}
      <p>
        Nombre de groupes de couleurs de maillots (2 équipes + arbitres / gardiens / entraîneurs…) :{' '}
        <input type="number" min="2" max="8" value={k} onChange={(e) => setK(Number(e.target.value))} />
      </p>
      <button onClick={lancer} disabled={Boolean(job)}>Lancer l'analyse</button>
      {video.etapes_faites?.etape1 && !job && <button onClick={onFini}>Passer à la suite →</button>}
      {job && <Job id={job} onFini={onFini} onErreur={onErreur} />}
    </section>
  )
}

function Analyse2({ video, onFini, onErreur }) {
  const calibrees = video.etapes_faites?.calibration ?? []
  const [image, setImage] = useState(calibrees.at(-1) ?? 0)
  const [job, setJob] = useState(null)

  const lancer = async () => {
    try {
      setJob((await api.etape2(video.nom, image)).job)
    } catch (e) {
      onErreur(e.message)
    }
  }

  return (
    <section>
      <h2>5. Positions en mètres, statistiques, heatmaps</h2>
      {calibrees.length === 0 ? (
        <p className="erreur">Aucune image calibrée : fais d'abord l'étape Calibration.</p>
      ) : (
        <p>
          Image calibrée de départ :{' '}
          <select value={image} onChange={(e) => setImage(Number(e.target.value))}>
            {calibrees.map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>{' '}
          <button onClick={lancer} disabled={Boolean(job)}>Lancer</button>{' '}
          {video.etapes_faites?.etape2 && !job && <button onClick={onFini}>Voir les résultats existants →</button>}
        </p>
      )}
      {job && <Job id={job} onErreur={onErreur} onFini={onFini} />}
    </section>
  )
}
