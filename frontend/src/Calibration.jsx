// Étape 4 : calibration en cliquant sur une image de la vidéo (remplace la fenêtre OpenCV de calibrate.py).
// Pour chaque repère demandé (coin de surface, point de penalty…), on clique dessus ou on le passe.
// Les clics sont convertis en pixels de l'image d'ORIGINE (l'image est affichée réduite à l'écran).
import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'

export default function Calibration({ video, onFini, onErreur }) {
  const [modele, setModele] = useState('surface_11')
  const [modeles, setModeles] = useState([])
  const [reperes, setReperes] = useState([])        // noms des repères, dans l'ordre
  const [numero, setNumero] = useState(Math.floor(video.images / 2))
  const [image, setImage] = useState(Math.floor(video.images / 2))   // image affichée (après « Afficher »)
  const [points, setPoints] = useState({})           // nom du repère -> [x, y] (pixels d'origine)
  const [indice, setIndice] = useState(0)            // repère en cours
  const [resultat, setResultat] = useState(null)
  const refImage = useRef(null)

  useEffect(() => {
    api.modeles().then(setModeles).catch((e) => onErreur(e.message))
  }, [onErreur])

  useEffect(() => {
    api
      .reperes(video.nom, modele)
      .then((r) => {
        setReperes(Object.keys(r.reperes))
        if (r.modele !== modele) setModele(r.modele)  // la config existante impose son modèle
      })
      .catch((e) => onErreur(e.message))
  }, [video.nom, modele, onErreur])

  const recommencer = () => {
    setPoints({})
    setIndice(0)
    setResultat(null)
  }

  const clic = (e) => {
    if (indice >= reperes.length) return
    const img = refImage.current
    const rect = img.getBoundingClientRect()
    // Position du clic dans l'image affichée, puis mise à l'échelle vers l'image d'origine
    const x = ((e.clientX - rect.left) / rect.width) * img.naturalWidth
    const y = ((e.clientY - rect.top) / rect.height) * img.naturalHeight
    setPoints({ ...points, [reperes[indice]]: [Math.round(x), Math.round(y)] })
    setIndice(indice + 1)
  }

  const annuler = () => {
    // Revient au dernier repère cliqué ou passé
    if (indice === 0) return
    const precedent = reperes[indice - 1]
    const { [precedent]: _, ...reste } = points
    setPoints(reste)
    setIndice(indice - 1)
  }

  const calculer = async () => {
    try {
      setResultat(await api.calibrer(video.nom, image, points))
    } catch (e) {
      onErreur(e.message)
    }
  }

  const nb = Object.keys(points).length
  const enCours = reperes[indice]

  return (
    <section>
      <h2>4. Calibration du terrain</h2>
      <p>
        Modèle de terrain :{' '}
        <select value={modele} onChange={(e) => { setModele(e.target.value); recommencer() }}>
          {modeles.map((m) => <option key={m}>{m}</option>)}
        </select>{' '}
        Image n° <input type="number" min="0" max={video.images - 1} value={numero} onChange={(e) => setNumero(Number(e.target.value))} />{' '}
        <button onClick={() => { setImage(numero); recommencer() }}>Afficher</button>
        <span className="note"> Choisis une image où le plus de repères sont visibles.</span>
      </p>

      <div className="consigne">
        {enCours ? (
          <>
            Clique : <strong>{enCours}</strong> ({indice + 1}/{reperes.length}){' '}
            <button onClick={() => setIndice(indice + 1)}>Passer (pas visible)</button>
          </>
        ) : (
          <>Tous les repères sont traités ({nb} cliqués).</>
        )}{' '}
        <button onClick={annuler} disabled={indice === 0}>Annuler le dernier</button>{' '}
        <button onClick={recommencer}>Tout recommencer</button>{' '}
        <button onClick={calculer} disabled={nb < 4}>Calculer ({nb} repères, 4 minimum, 5+ pour vérifier)</button>
      </div>

      <div className="zone-clic">
        <img ref={refImage} src={api.urlImage(video.nom, image)} alt={`image ${image}`} onClick={clic} draggable={false} />
        {refImage.current &&
          Object.entries(points).map(([nom, [x, y]]) => (
            <span
              key={nom}
              className="point"
              title={nom}
              style={{
                left: `${(100 * x) / refImage.current.naturalWidth}%`,
                top: `${(100 * y) / refImage.current.naturalHeight}%`,
              }}
            />
          ))}
      </div>

      {resultat && (
        <div className="resultat-calib">
          <h3>Erreur moyenne : {resultat.erreur_moyenne_m} m</h3>
          {!resultat.verifiable && <p className="erreur">Avec 4 repères exactement, l'erreur vaut toujours 0 : ce n'est pas une preuve. Clique 5 repères ou plus.</p>}
          <table>
            <tbody>
              {Object.entries(resultat.erreurs_m).map(([nom, err]) => (
                <tr key={nom} className={err > 1 ? 'mauvais' : ''}><td>{nom}</td><td>{err} m</td></tr>
              ))}
            </tbody>
          </table>
          <p>Vérifie que les lignes roses tombent sur les vraies lignes du terrain :</p>
          {resultat.controle && <img className="large" src={`${resultat.controle}?t=${Date.now()}`} alt="contrôle" />}
          <button onClick={onFini}>La calibration est bonne → continuer</button>
        </div>
      )}
    </section>
  )
}
